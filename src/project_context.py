"""Whole-course knowledge index: the team's project + the course lectures, not just the slides.

Walks a course folder (e.g. ``UIT-HK5/Trí tuệ nhân tạo cho hệ thống nhúng``), extracts text from
.md/.txt/.py/.ipynb/.docx/.pptx/.pdf, cuts it into ~1000-character chunks tagged with their file
path, and ranks them for a spoken question with BM25 (unigrams + bigrams). Chunks are split into
two pools so the answer is anchored on what the team actually did:

- ``project``: the team's repo, report chapters, proposals, reviews (everything not a lecture);
- ``course``: lecture transcripts, lecture summaries, lecture slides.

Extraction is cached per file (mtime + size) because OneDrive folders are slow to read.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import time
import unicodedata
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from src.slide_extractor import SlideDeckContext, extract_hotwords_from_texts

TEXT_EXTS = {".md", ".txt", ".py", ".ipynb", ".docx", ".pptx", ".pdf", ".zip"}
# Inside zips: drop checksum/class lists and per-image label folders.
ZIP_SKIP_NAMES = {"classes.txt", "requirements.txt"}
ZIP_SKIP_DIRS = {"labels", "images", "__pycache__", "__macosx"}
MAX_ZIP_BYTES = 150 * 1024 * 1024  # bigger zips are image datasets
MAX_ZIP_MEMBERS = 300
SKIP_DIR_NAMES = {
    ".git", "node_modules", ".venv", "venv", "env", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ipynb_checkpoints", "dist", "build", ".cache", "site-packages",
}
# Folder-name prefixes that hold templates, not content (e.g. "Mẫu thực hiện đồ án").
SKIP_DIR_PREFIXES = ("mẫu",)
# Any path part containing one of these marks lecture material rather than the team's own work.
COURSE_HINTS = ("bài giảng", "tài liệu học tập", "transcript", "lecture")

MAX_TEXT_FILE_BYTES = 2_000_000
MAX_PDF_PAGES = 300
CHUNK_CHARS = 1000
CHUNK_OVERLAP = 150
CACHE_VERSION = 2
CODE_WEIGHT = 0.6
_HOTWORD_RE = re.compile(r"^(?=.*[A-Z0-9-])[A-Za-z][A-Za-z0-9.+-]*$")
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "project_index"

_VI_STOPWORDS = {
    "là", "của", "và", "các", "có", "được", "trong", "cho", "với", "những", "một", "này", "thì",
    "em", "thầy", "cô", "không", "để", "khi", "như", "về", "ra", "đã", "sẽ", "nào", "gì", "sao",
    "tại", "bạn", "các", "mà", "hay", "hoặc", "nếu", "vì", "do", "từ", "theo", "nhé", "ạ", "à",
    "vậy", "đó", "đây", "kia", "lại", "rồi", "cũng", "còn", "nữa", "thế", "làm", "the", "and",
    "for", "with", "that", "this", "from", "are", "was", "is", "of", "to", "in", "on", "a",
}
_TOKEN_RE = re.compile(r"[0-9a-zà-ỹđ_]+(?:[-.][0-9a-zà-ỹđ_]+)*")
_TIMESTAMP_RE = re.compile(r"^\[(\d{1,2}:\d{2}:\d{2})\]\s*")


HEADING_ONLY_CHARS = 120


@dataclass
class ContextChunk:
    """One retrievable piece of the course folder."""

    source: str  # path relative to the indexed root
    kind: str  # "project" or "course"
    title: str
    text: str

    def snippet(self, max_chars: int = 600, question: str | None = None) -> str:
        """Compact text; with a question, the window holding most of its words is returned."""
        text = " ".join(self.text.split())
        if len(text) <= max_chars:
            return text
        start = 0
        if question:
            low = unicodedata.normalize("NFC", text).lower()
            words = {t for t in _terms(question) if " " not in t and len(t) >= 3}
            hits = sorted(m.start() for w in words for m in re.finditer(re.escape(w), low))
            best = -1
            for h in hits:
                cand = max(0, h - max_chars // 5)
                score = sum(1 for x in hits if cand <= x < cand + max_chars)
                if score > best:
                    best, start = score, cand
            start = min(start, len(text) - max_chars)
            if start > 0:
                space = text.find(" ", start)
                start = space + 1 if 0 <= space < start + 30 else start
        body = text[start : start + max_chars - 6].strip()
        return ("..." if start > 0 else "") + body + ("..." if start + max_chars - 6 < len(text) else "")


@dataclass
class ProjectContext:
    """Indexed course folder with BM25 retrieval split into project / course pools."""

    root: str
    chunks: list[ContextChunk] = field(default_factory=list)
    brief: str = ""
    hotwords: list[str] = field(default_factory=list)
    file_count: int = 0
    _postings: dict[str, list[tuple[int, int]]] = field(default_factory=dict, repr=False)
    _doc_len: list[int] = field(default_factory=list, repr=False)
    _avg_len: float = 1.0

    def __post_init__(self) -> None:
        self._build_bm25()

    def _build_bm25(self) -> None:
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        doc_len: list[int] = []
        for idx, chunk in enumerate(self.chunks):
            terms = _terms(f"{chunk.title} {chunk.text}")
            doc_len.append(len(terms))
            for term, tf in Counter(terms).items():
                postings[term].append((idx, tf))
        self._postings = dict(postings)
        self._doc_len = doc_len
        self._avg_len = (sum(doc_len) / len(doc_len)) if doc_len else 1.0

    def search(self, question: str, top_k: int = 3, kind: str | None = None) -> list[ContextChunk]:
        """BM25 ranking (k1=1.5, b=0.75) over unigram + bigram terms."""
        q_terms = set(_terms(question))
        if not q_terms or not self.chunks:
            return []
        n_docs = len(self.chunks)
        scores: dict[int, float] = defaultdict(float)
        k1, b = 1.5, 0.75
        for term in q_terms:
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = math.log(1.0 + (n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            weight = 1.5 if " " in term else 1.0  # bigram hits are more specific
            for idx, tf in plist:
                norm = tf + k1 * (1 - b + b * self._doc_len[idx] / self._avg_len)
                scores[idx] += weight * idf * tf * (k1 + 1) / norm
        for idx in scores:
            # Prose (reports, notes, transcripts) explains *why*; code is a weaker answer source.
            if self.chunks[idx].source.lower().endswith(".py"):
                scores[idx] *= CODE_WEIGHT
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        out: list[ContextChunk] = []
        seen_sources: Counter[str] = Counter()
        for idx, _score in ranked:
            chunk = self.chunks[idx]
            if kind is not None and chunk.kind != kind:
                continue
            if seen_sources[chunk.source] >= 2:  # keep variety: at most 2 chunks per file
                continue
            seen_sources[chunk.source] += 1
            out.append(self._with_body(idx))
            if len(out) >= top_k:
                break
        return out

    def _with_body(self, idx: int) -> ContextChunk:
        """A chunk that is only a heading says nothing by itself: add the section below it."""
        chunk = self.chunks[idx]
        if len(chunk.text) >= HEADING_ONLY_CHARS or idx + 1 >= len(self.chunks):
            return chunk
        below = self.chunks[idx + 1]
        if below.source != chunk.source:
            return chunk
        return ContextChunk(chunk.source, chunk.kind, chunk.title, f"{chunk.text}\n{below.text}")

    def retrieve(
        self, question: str, k_project: int = 3, k_course: int = 2
    ) -> tuple[list[ContextChunk], list[ContextChunk]]:
        return (
            self.search(question, top_k=k_project, kind="project"),
            self.search(question, top_k=k_course, kind="course"),
        )

    def build_whisper_prompt(self, max_terms: int = 20) -> str:
        terms = self.hotwords[:max_terms]  # terms only, see SlideDeckContext.build_whisper_prompt
        return ", ".join(terms) + "." if terms else ""

    def stats(self) -> dict[str, int]:
        kinds = Counter(c.kind for c in self.chunks)
        return {
            "files": self.file_count,
            "chunks": len(self.chunks),
            "project_chunks": kinds.get("project", 0),
            "course_chunks": kinds.get("course", 0),
        }


# Words that pass the "technical term" shape test but do not help Whisper hear a question.
_HOTWORD_NOISE = {
    "readme", "dataset", "classifier", "todo", "fixme", "http", "https", "www", "html", "pdf",
    "docx", "pptx", "jpg", "png", "utf-8", "trung", "hcm", "uit", "vnu", "tp-hcm",
    "mssv", "ths", "pgs", "ts", "gv", "sv", "github",
}
_MAX_HOTWORD_LEN = 24


def _is_noise_hotword(term: str) -> bool:
    low = term.lower()
    # A plain Capitalized word ("Khang", "Drive", "Pruning") is a name or ordinary English that
    # Whisper already spells; keep acronyms, CamelCase, digits and hyphens only.
    if not re.search(r"[A-Z].*[A-Z]|\d|-", term):
        return True
    if re.fullmatch(r"[IVX]+", term):  # roman numerals in headings
        return True
    if re.search(r"-(?:of|to|the|and|in|on|for|a|an)?$", low):  # cut-off phrases: "Chain-of", "end-to", "ghi-"
        return True
    if low in _HOTWORD_NOISE or len(term) > _MAX_HOTWORD_LEN or term.count("-") >= 3:
        return True
    # Slugs from file names: "bgtvt-kem", "quy-chuan", "information-16" (lowercase word + number).
    return bool(re.fullmatch(r"[a-z]+-\d+", term))


def _title_from_filename(chunk: ContextChunk) -> bool:
    """PDF pages / sections titled after their file ("51-bgtvt-kem - trang 3") repeat the file slug."""
    stem = Path(chunk.source).stem.lower()
    return bool(stem) and stem in chunk.title.lower()


def rank_project_hotwords(chunks: list[ContextChunk], max_terms: int = 60) -> list[str]:
    """Rank technical terms by how many files use them, so one huge file cannot flood the list.

    Code is skipped (adds "self" / "return"), as are titles made from file names. Only real
    technical shapes survive (acronyms, CamelCase, digits, hyphens) such as INT8, TinyML, ESP32-S3:
    plain words and unaccented Vietnamese ("trong", "theo") would mislead Whisper.
    """
    per_file: dict[str, list[str]] = defaultdict(list)
    for c in chunks:
        if c.source.lower().endswith(".py"):
            continue
        text = c.text if _title_from_filename(c) else f"{c.title}\n{c.text}"
        per_file[c.source].append(text)

    doc_freq: Counter[str] = Counter()
    total: Counter[str] = Counter()
    casing: dict[str, Counter[str]] = defaultdict(Counter)
    for texts in per_file.values():
        seen: set[str] = set()
        for term in extract_hotwords_from_texts(texts, max_terms=200):
            if not (_HOTWORD_RE.match(term) and len(term) >= 3) or _is_noise_hotword(term):
                continue
            key = term.lower()
            casing[key][term] += 1
            if key not in seen:
                seen.add(key)
                doc_freq[key] += 1
            total[key] += 1

    min_df = 2 if len(per_file) >= 5 else 1  # a term found in one file of a big folder is usually a slug
    ranked = sorted(
        (k for k in doc_freq if doc_freq[k] >= min_df),
        key=lambda k: (doc_freq[k], total[k]),
        reverse=True,
    )
    return [casing[k].most_common(1)[0][0] for k in ranked[:max_terms]]


def merged_hotwords(deck: SlideDeckContext | None, project: ProjectContext | None) -> list[str] | None:
    """Slide terms first (most specific to the talk), then project/course terms, deduplicated."""
    terms: list[str] = []
    seen: set[str] = set()
    for t in (deck.hotwords if deck else []) + (project.hotwords if project else []):
        if t.lower() not in seen:
            seen.add(t.lower())
            terms.append(t)
    return terms or None


def whisper_prompt(deck: SlideDeckContext | None, project: ProjectContext | None) -> str | None:
    """Slide terms first, then folder terms, as one short comma list (no lead-in sentence)."""
    terms = (merged_hotwords(deck, project) or [])[:20]
    return ", ".join(terms) + "." if terms else None


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

def _terms(text: str) -> list[str]:
    tokens = [
        t for t in _TOKEN_RE.findall(unicodedata.normalize("NFC", text).lower())
        if t not in _VI_STOPWORDS and not (t.isdigit() and len(t) < 2)
    ]
    bigrams = [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
    return tokens + bigrams


# ---------------------------------------------------------------------------
# File discovery & extraction
# ---------------------------------------------------------------------------

def iter_source_files(root: Path) -> Iterable[Path]:
    """Yield indexable files under root, skipping tooling dirs, templates and duplicates."""
    files: list[Path] = []
    for path in root.rglob("*"):
        rel_parts = path.relative_to(root).parts
        if any(
            p in SKIP_DIR_NAMES or p.lower().startswith(SKIP_DIR_PREFIXES) for p in rel_parts[:-1]
        ):
            continue
        if path.is_file() and path.suffix.lower() in TEXT_EXTS:
            files.append(path)
    stems_with_docx = {p.with_suffix("").as_posix().lower() for p in files if p.suffix.lower() == ".docx"}
    for path in sorted(files):
        # A PDF exported from a .docx next to it adds nothing but duplicates.
        if path.suffix.lower() == ".pdf" and path.with_suffix("").as_posix().lower() in stems_with_docx:
            continue
        yield path


def classify_kind(rel_path: str) -> str:
    low = unicodedata.normalize("NFC", rel_path).lower()
    return "course" if any(h in low for h in COURSE_HINTS) else "project"


def extract_sections(path: Path) -> list[tuple[str, str, str]]:
    """Return (member, section title, text) triples for one file; member is "" except inside a .zip.

    Empty list if the file has no readable text.
    """
    if path.suffix.lower() == ".zip":
        return _read_zip(path)
    if path.suffix.lower() in {".md", ".txt", ".py", ".ipynb"} and path.stat().st_size > MAX_TEXT_FILE_BYTES:
        return []
    return [("", title, text) for title, text in _sections_from_bytes(path.name, path.read_bytes())]


def _sections_from_bytes(name: str, data: bytes) -> list[tuple[str, str]]:
    suffix = Path(name).suffix.lower()
    stem = Path(name).stem
    if suffix in {".md", ".txt", ".py"}:
        raw = data.decode("utf-8", errors="ignore")
        if suffix == ".md":
            return _split_markdown(raw, stem)
        if suffix == ".txt":
            return _split_transcript(raw, stem)
        return [(Path(name).name, raw)]
    if suffix == ".ipynb":
        return _read_ipynb(name, data)
    if suffix == ".docx":
        return _read_docx(stem, data)
    if suffix == ".pptx":
        return _read_pptx(stem, data)
    if suffix == ".pdf":
        return _read_pdf(stem, data)
    return []


def _zip_member_wanted(info: zipfile.ZipInfo) -> bool:
    name = info.filename.replace("\\", "/")
    base = name.rsplit("/", 1)[-1].lower()
    if info.is_dir() or Path(base).suffix not in TEXT_EXTS - {".zip"}:
        return False
    if info.file_size > MAX_TEXT_FILE_BYTES or base in ZIP_SKIP_NAMES or base.startswith("sha256"):
        return False
    # YOLO label files (one tiny .txt per image) are data, not documentation.
    return not any(part in ZIP_SKIP_DIRS for part in name.lower().split("/")[:-1])


def _read_zip(path: Path) -> list[tuple[str, str, str]]:
    """Text documents inside a handoff/model .zip (reports, READMEs, scripts).

    Only the zip's directory and the wanted members are read, so big image/model bundles stay cheap;
    zips above MAX_ZIP_BYTES (datasets) are skipped entirely.
    """
    if path.stat().st_size > MAX_ZIP_BYTES:
        return []
    out: list[tuple[str, str, str]] = []
    try:
        with zipfile.ZipFile(path) as zf:
            members = [i for i in zf.infolist() if _zip_member_wanted(i)][:MAX_ZIP_MEMBERS]
            for info in members:
                for title, text in _sections_from_bytes(info.filename, zf.read(info)):
                    out.append((info.filename, title, text))
    except (zipfile.BadZipFile, OSError):
        return []
    return out


def _split_markdown(raw: str, fallback: str) -> list[tuple[str, str]]:
    sections = [s.strip() for s in re.split(r"(?m)^(?=#{1,4}\s+)", raw) if s.strip()]
    out = []
    for sec in sections:
        first = sec.splitlines()[0]
        title = first.lstrip("#").strip() if first.startswith("#") else fallback
        out.append((title[:100] or fallback, sec))
    return out


def _split_transcript(raw: str, fallback: str) -> list[tuple[str, str]]:
    """Strip "[hh:mm:ss]" prefixes (keeps the first time of each block in the title)."""
    lines = raw.splitlines()
    if not any(_TIMESTAMP_RE.match(line) for line in lines[:20]):
        return [(fallback, raw)]
    blocks: list[tuple[str, str]] = []
    buf: list[str] = []
    start = None
    size = 0
    for line in lines:
        m = _TIMESTAMP_RE.match(line)
        text = _TIMESTAMP_RE.sub("", line).strip()
        if not text:
            continue
        if start is None:
            start = m.group(1) if m else "?"
        buf.append(text)
        size += len(text) + 1
        if size >= CHUNK_CHARS:
            blocks.append((f"{fallback} @{start}", " ".join(buf)))
            buf, size, start = [], 0, None
    if buf:
        blocks.append((f"{fallback} @{start}", " ".join(buf)))
    return blocks


def _read_docx(stem: str, data: bytes) -> list[tuple[str, str]]:
    try:
        xml = zipfile.ZipFile(io.BytesIO(data)).read("word/document.xml").decode("utf-8", errors="ignore")
    except (KeyError, zipfile.BadZipFile):
        return []
    paragraphs = []
    for para in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        text = "".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", para))
        text = _unescape_xml(text).strip()
        if text:
            paragraphs.append(text)
    return [(stem, "\n".join(paragraphs))] if paragraphs else []


def _unescape_xml(text: str) -> str:
    return (
        text.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
        .replace("&apos;", "'").replace("&amp;", "&")
    )


def _read_pptx(stem: str, data: bytes) -> list[tuple[str, str]]:
    from pptx import Presentation

    out = []
    for idx, slide in enumerate(Presentation(io.BytesIO(data)).slides, start=1):
        texts = [s.text.strip() for s in slide.shapes if getattr(s, "text", "") and s.text.strip()]
        if texts:
            out.append((f"{stem} - slide {idx}", "\n".join(texts)))
    return out


def _read_pdf(stem: str, data: bytes) -> list[tuple[str, str]]:
    try:
        import pymupdf as fitz
    except ImportError:  # older PyMuPDF
        import fitz

    out = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for idx, page in enumerate(doc, start=1):
            if idx > MAX_PDF_PAGES:
                break
            text = page.get_text("text").strip()
            if len(text) >= 40:  # image-only pages (screenshots) carry no usable text
                out.append((f"{stem} - trang {idx}", text))
    return out


def _read_ipynb(name: str, data: bytes) -> list[tuple[str, str]]:
    try:
        nb = json.loads(data.decode("utf-8", errors="ignore"))
    except json.JSONDecodeError:
        return []
    cells = []
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", []))
        if src.strip():
            cells.append(src)
    return [(Path(name).name, "\n\n".join(cells))] if cells else []


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Window text on paragraph / line boundaries into ~size-char pieces with overlap."""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = max(text.rfind("\n", start + size // 2, end), text.rfind(". ", start + size // 2, end))
            if cut > start:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


# ---------------------------------------------------------------------------
# Brief + build with cache
# ---------------------------------------------------------------------------

def find_brief(root: Path, chunks: list[ContextChunk], brief_path: str | Path | None = None,
               max_chars: int = 900) -> str:
    """Project summary always sent with the question: --context-brief file, else the top README."""
    if brief_path:
        text = Path(brief_path).read_text(encoding="utf-8", errors="ignore")
    else:
        readmes = sorted(
            {
                c.source
                for c in chunks
                if c.kind == "project"
                and Path(c.source).name.lower() == "readme.md"
                and (root / c.source).is_file()  # not a README inside a .zip
            },
            key=lambda s: (len(Path(s).parts), s),
        )
        if not readmes:
            return ""
        text = _summary_part((root / readmes[0]).read_text(encoding="utf-8", errors="ignore"))
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)|<[^>]+>", "", text)  # drop images / badges / html
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text if len(text) <= max_chars else text[: max_chars - 3].rstrip() + "..."


def build_multi_context(
    roots: str | Path | Iterable[str | Path],
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    brief_path: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> ProjectContext:
    """Index several folders (e.g. the local course folder + the team's synced Google Drive folder).

    With more than one folder, each chunk's source is prefixed with its folder name so the
    payload says where a passage came from. Identical text found in several folders is kept once;
    the brief comes from the first folder that has one.
    """
    root_list = [roots] if isinstance(roots, (str, Path)) else list(roots)
    if not root_list:
        raise ValueError("No context folder given")
    contexts = [build_project_context(r, cache_dir=cache_dir, brief_path=brief_path, progress=progress) for r in root_list]
    if len(contexts) == 1:
        return contexts[0]

    chunks: list[ContextChunk] = []
    seen_text: set[str] = set()
    hotwords: list[str] = []
    seen_hot: set[str] = set()
    for ctx in contexts:
        name = Path(ctx.root).name
        for c in ctx.chunks:
            key = hashlib.sha1(" ".join(c.text.split()).encode("utf-8")).hexdigest()
            if key in seen_text:
                continue
            seen_text.add(key)
            chunks.append(ContextChunk(source=f"{name}/{c.source}", kind=c.kind, title=c.title, text=c.text))
        for h in ctx.hotwords:
            if h.lower() not in seen_hot:
                seen_hot.add(h.lower())
                hotwords.append(h)
    return ProjectContext(
        root="; ".join(ctx.root for ctx in contexts),
        chunks=chunks,
        brief=next((ctx.brief for ctx in contexts if ctx.brief), ""),
        hotwords=hotwords[:60],
        file_count=sum(ctx.file_count for ctx in contexts),
    )


def _summary_part(readme: str) -> str:
    """Title + "Đề tài" line + the summary section of a README (skips class/teacher metadata)."""
    lines = readme.splitlines()
    title = next((l.lstrip("#").strip() for l in lines if l.startswith("# ")), "")
    topic = next((l.strip() for l in lines if l.strip().lower().startswith(("đề tài", "topic"))), "")
    sections = re.split(r"(?m)^(?=#{2,3}\s+)", readme)
    summary = next(
        (
            s.strip()
            for s in sections
            if s.startswith("#") and any(k in s.splitlines()[0].lower() for k in ("tóm tắt", "summary", "overview", "giới thiệu"))
        ),
        "",
    )
    if not summary:
        return readme
    return "\n".join(part for part in (title, topic, summary) if part)


def _cache_file(root: Path, cache_dir: Path) -> Path:
    digest = hashlib.sha1(str(root.resolve()).encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{digest}.json"


def build_project_context(
    root: str | Path,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    brief_path: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> ProjectContext:
    """Index a course folder. Unchanged files are served from the per-file cache."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Context folder not found: {root}")

    cache: dict = {}
    cache_path = _cache_file(root, Path(cache_dir)) if cache_dir else None
    if cache_path and cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data.get("version") == CACHE_VERSION:
                cache = data.get("files", {})
        except (json.JSONDecodeError, OSError):
            cache = {}

    new_cache: dict = {}
    chunks: list[ContextChunk] = []
    seen_text: set[str] = set()
    file_count = 0
    t0 = time.perf_counter()
    for path in iter_source_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            st = path.stat()
        except OSError:
            continue
        sig = [st.st_mtime_ns, st.st_size]
        entry = cache.get(rel)
        if entry and entry.get("sig") == sig:
            file_chunks = [ContextChunk(**c) for c in entry["chunks"]]
        else:
            if progress:
                progress(f"Đang đọc {rel}")
            kind = classify_kind(rel)
            try:
                sections = extract_sections(path)
            except Exception as exc:  # unreadable/corrupt file: skip, keep indexing
                if progress:
                    progress(f"Bỏ qua {rel}: {exc}")
                sections = []
            file_chunks = []
            for member, title, text in sections:
                source = f"{rel}/{member}" if member else rel
                for piece in chunk_text(text):
                    file_chunks.append(
                        ContextChunk(source=source, kind=classify_kind(source) if member else kind, title=title, text=piece)
                    )
        new_cache[rel] = {"sig": sig, "chunks": [asdict(c) for c in file_chunks]}
        # Submission folders often hold copies of the repo/report: keep the first copy only.
        unique = []
        for c in file_chunks:
            key = hashlib.sha1(" ".join(c.text.split()).encode("utf-8")).hexdigest()
            if key not in seen_text:
                seen_text.add(key)
                unique.append(c)
        if unique:
            file_count += 1
            chunks.extend(unique)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"version": CACHE_VERSION, "root": str(root), "files": new_cache}, ensure_ascii=False),
            encoding="utf-8",
        )

    # Hotwords from prose only: code adds noise like "self" / "return" to Whisper's prompt.
    # Keep only real technical terms (acronyms, CamelCase, digits, hyphens) such as INT8, TinyML,
    # ESP32-S3; plain words and unaccented Vietnamese ("trong", "theo") would mislead Whisper.
    hotwords = rank_project_hotwords(chunks)
    ctx = ProjectContext(
        root=str(root),
        chunks=chunks,
        brief=find_brief(root, chunks, brief_path),
        hotwords=hotwords,
        file_count=file_count,
    )
    if progress:
        s = ctx.stats()
        progress(
            f"Index xong {s['files']} file, {s['chunks']} đoạn "
            f"(đồ án {s['project_chunks']}, môn học {s['course_chunks']}) "
            f"trong {time.perf_counter() - t0:.1f}s"
        )
    return ctx
