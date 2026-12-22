"""Match the teacher's question to a numbered evidence item and open it on screen.

An evidence folder ("Mở nhanh khi thầy hỏi") looks like:

    <folder>/_he_thong/mo.py          python mo.py NN opens item NN (VS Code at the line, images, web)
    <folder>/_he_thong/tu_khoa.json   optional {"NN": ["keyword", ...]} written for spoken questions
    <folder>/1 .../NN <title>.bat     one launcher per item

Item titles are read from mo.py's MUC dict as text (the file is never imported), so a broken
evidence script cannot crash the Q&A tool.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

ENGINE_REL = Path("_he_thong") / "mo.py"
KEYWORDS_REL = Path("_he_thong") / "tu_khoa.json"

_ITEM_RE = re.compile(r'^\s*"(\d{2})":\s*dict\(\s*ten="([^"]+)"', re.MULTILINE)
_WORD_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")
# Words that appear in almost every question and say nothing about which item to open.
_STOP = {
    "em", "thay", "co", "cho", "cua", "la", "va", "voi", "thi", "nay", "do", "khong", "gi", "sao", "vi",
    "nhu", "the", "nao", "bao", "nhieu", "mot", "cac", "nhung", "duoc", "trong", "tren", "ra", "vao",
    "di", "den", "nhom", "minh", "hoi", "xem", "mo", "chi", "noi", "lai", "tai", "khi", "da", "can",
    "phan", "cai", "o", "ve", "tu", "de", "ma", "hay", "con", "nua", "a", "ha", "nhe", "oi",
    "lam", "chon", "vay", "dau", "roi", "chua", "nhi", "ay", "kia", "dang", "se", "bi",
}


def fold(text: str) -> str:
    """Lowercase and strip Vietnamese diacritics so 'lượng tử' matches 'luong tu' from STT."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def _words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(fold(text)) if w not in _STOP]


@dataclass
class EvidenceItem:
    code: str
    title: str
    keywords: list[str] = field(default_factory=list)
    bat_path: Path | None = None


@dataclass
class EvidenceMatch:
    item: EvidenceItem
    score: float


class EvidenceCatalog:
    """The numbered evidence items of one folder, with a fast keyword matcher."""

    def __init__(self, root: str | Path, items: list[EvidenceItem]) -> None:
        self.root = Path(root)
        self.items = items
        self._by_code = {it.code: it for it in items}
        # Single words count by rarity: 'int8' in 10 items says less than 'soak' in one.
        df: dict[str, int] = {}
        for it in items:
            for w in set(self._item_words(it)):
                df[w] = df.get(w, 0) + 1
        self._df = df

    @classmethod
    def load(cls, root: str | Path) -> EvidenceCatalog:
        root = Path(root)
        engine = root / ENGINE_REL
        text = engine.read_text(encoding="utf-8", errors="replace")
        items = [EvidenceItem(code=c, title=t) for c, t in _ITEM_RE.findall(text)]
        if not items:
            raise ValueError(f"không đọc được mục nào trong {engine}")
        by_code = {it.code: it for it in items}
        for bat in root.rglob("*.bat"):
            m = re.match(r"(\d{2})\s+(.+)\.bat$", bat.name)
            if m and m.group(1) in by_code:
                it = by_code[m.group(1)]
                it.bat_path = bat
                it.keywords.append(m.group(2))
        kw_file = root / KEYWORDS_REL
        if kw_file.is_file():
            extra = json.loads(kw_file.read_text(encoding="utf-8-sig"))
            for code, words in extra.items():
                if code in by_code and isinstance(words, list):
                    by_code[code].keywords.extend(str(w) for w in words)
        return cls(root, items)

    def get(self, code: str) -> EvidenceItem | None:
        return self._by_code.get(code.zfill(2))

    @staticmethod
    def _item_words(it: EvidenceItem) -> list[str]:
        return _words(" ".join([it.title, *it.keywords]))

    def match(self, question: str, top_k: int = 3) -> list[EvidenceMatch]:
        q = " " + " ".join(_WORD_RE.findall(fold(question))) + " "
        q_words = set(_words(question))
        n = max(len(self.items), 1)
        out: list[EvidenceMatch] = []
        for it in self.items:
            score = 0.0
            for w in set(self._item_words(it)) & q_words:
                score += 1.0 + (n / self._df.get(w, n)) ** 0.5 / 2
            # A whole keyword phrase heard in the question is the strongest signal.
            for kw in it.keywords:
                phrase = " ".join(_WORD_RE.findall(fold(kw)))
                if " " in phrase and f" {phrase} " in q:
                    score += 2.0 + phrase.count(" ")
            if score > 0:
                out.append(EvidenceMatch(it, round(score, 2)))
        out.sort(key=lambda m: m.score, reverse=True)
        return out[:top_k]

    def best(self, question: str, min_score: float = 3.0, min_margin: float = 1.0) -> EvidenceMatch | None:
        """The item to open, or None when no item is clearly the one the teacher means."""
        ranked = self.match(question, top_k=2)
        if not ranked or ranked[0].score < min_score:
            return None
        if len(ranked) > 1 and ranked[0].score - ranked[1].score < min_margin:
            return None
        return ranked[0]

    def open(self, code: str) -> str:
        """Open item `code` in its own console window (the .bat keeps it open with 'pause')."""
        it = self.get(code)
        if it is None:
            raise KeyError(f"không có mục bằng chứng {code}")
        new_console = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        if it.bat_path is not None:
            subprocess.Popen(["cmd", "/c", str(it.bat_path)], cwd=str(it.bat_path.parent), creationflags=new_console)
        else:
            subprocess.Popen(
                [sys.executable, "-B", "-X", "utf8", str(self.root / ENGINE_REL), it.code],
                cwd=str(self.root / ENGINE_REL.parent),
                creationflags=new_console,
            )
        return f"{it.code} {it.title}"


def find_evidence_folder(search_dirs: list[str] | None, max_depth: int = 3) -> Path | None:
    """Find a folder holding _he_thong/mo.py inside (or right next to) the course folders."""
    for d in search_dirs or []:
        base = Path(d)
        if not base.is_dir():
            continue
        if (base / ENGINE_REL).is_file():
            return base
        frontier = [base]
        for _ in range(max_depth):
            nxt: list[Path] = []
            for p in frontier:
                try:
                    children = [c for c in p.iterdir() if c.is_dir() and not c.name.startswith((".", "_"))]
                except OSError:
                    continue
                for c in children:
                    if (c / ENGINE_REL).is_file():
                        return c
                nxt.extend(children)
            frontier = nxt
    return None
