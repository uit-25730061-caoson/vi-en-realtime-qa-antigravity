"""Unit tests for the whole-course (team project + lectures) context index."""

import os
import zipfile
from pathlib import Path

from src.antigravity_bridge import AntigravityBridge
from src.project_context import build_project_context, chunk_text, classify_kind


def _write_docx(path: Path, paragraphs: list[str]) -> None:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", xml)


def _make_course(root: Path) -> Path:
    repo = root / "Đồ án" / "edgeai-repo"
    repo.mkdir(parents=True)
    (repo / "README.md").write_text(
        "# Đồ án biển báo\n\nĐề tài: Nhận diện biển báo cho xe máy trên ESP32-S3\n\n"
        "- Giảng viên: thầy A\n\n## Tóm tắt đề tài\n\nNhóm lượng tử hóa INT8 mô hình MobileNetV2.\n",
        encoding="utf-8",
    )
    (repo / "quantization_report.md").write_text(
        "# Lượng tử hóa\n\n## Kết quả INT8\n\nINT8 giảm kích thước mô hình 3,3 lần, Top-1 tụt 2,98 pp so với FP32.\n",
        encoding="utf-8",
    )
    (repo / ".git").mkdir()
    (repo / ".git" / "notes.md").write_text("lượng tử hóa INT8 trong git", encoding="utf-8")

    # A submission folder that duplicates the repo report must not produce duplicate chunks.
    sub = root / "Đồ án" / "Nộp cuối kỳ"
    sub.mkdir(parents=True)
    (sub / "quantization_report.md").write_text(
        (repo / "quantization_report.md").read_text(encoding="utf-8"), encoding="utf-8"
    )

    _write_docx(root / "Chương 3.docx", ["Chương 3 thiết kế", "Nhóm dùng pruning có cấu trúc 30% trước khi lượng tử hóa."])

    tpl = root / "Mẫu thực hiện đồ án"
    tpl.mkdir()
    (tpl / "mau.md").write_text("# Mẫu\n\nlượng tử hóa INT8 mẫu báo cáo", encoding="utf-8")

    tr = root / "Video bài giảng" / "Transcript"
    tr.mkdir(parents=True)
    (tr / "Buổi 5.txt").write_text(
        "[00:10:00] Hôm nay thầy nói về lượng tử hóa.\n[00:10:05] FP32 sang INT8 giảm bốn lần bộ nhớ.\n",
        encoding="utf-8",
    )
    return root


def test_index_reads_formats_skips_noise_and_splits_kinds(tmp_path: Path) -> None:
    root = _make_course(tmp_path / "course")
    ctx = build_project_context(root, cache_dir=tmp_path / "cache")

    sources = {c.source for c in ctx.chunks}
    assert "Chương 3.docx" in sources
    assert "Video bài giảng/Transcript/Buổi 5.txt" in sources
    assert not any(".git" in s for s in sources)
    assert not any(s.startswith("Mẫu") for s in sources)
    # duplicate report text kept once
    texts = [" ".join(c.text.split()) for c in ctx.chunks]
    assert len(texts) == len(set(texts))

    transcript = next(c for c in ctx.chunks if c.source.endswith("Buổi 5.txt"))
    assert transcript.kind == "course"
    assert "[00:10:00]" not in transcript.text
    assert transcript.title == "Buổi 5 @00:10:00"


def test_retrieve_returns_project_and_course_pools(tmp_path: Path) -> None:
    ctx = build_project_context(_make_course(tmp_path / "course"), cache_dir=None)
    done, course = ctx.retrieve("Tại sao nhóm lượng tử hóa INT8 mà không dùng FP32?")
    assert done and all(c.kind == "project" for c in done)
    assert any(c.source.endswith("edgeai-repo/quantization_report.md") for c in done)
    assert course and course[0].source.endswith("Buổi 5.txt")

    pruning, _ = ctx.retrieve("Nhóm có dùng pruning không?")
    assert pruning[0].source == "Chương 3.docx"


def test_brief_uses_readme_summary_not_metadata(tmp_path: Path) -> None:
    ctx = build_project_context(_make_course(tmp_path / "course"), cache_dir=None)
    assert "Đề tài: Nhận diện biển báo" in ctx.brief
    assert "MobileNetV2" in ctx.brief
    assert "Giảng viên" not in ctx.brief


def test_cache_reuses_unchanged_files_and_rereads_changed(tmp_path: Path) -> None:
    root = _make_course(tmp_path / "course")
    cache = tmp_path / "cache"
    build_project_context(root, cache_dir=cache)

    read: list[str] = []
    build_project_context(root, cache_dir=cache, progress=read.append)
    assert not [m for m in read if m.startswith("Đang đọc")]

    report = root / "Đồ án" / "edgeai-repo" / "quantization_report.md"
    report.write_text("# Lượng tử hóa\n\nBản mới: dùng QAT thay vì PTQ.\n", encoding="utf-8")
    os.utime(report, ns=(report.stat().st_atime_ns, report.stat().st_mtime_ns + 5_000_000_000))
    read.clear()
    ctx = build_project_context(root, cache_dir=cache, progress=read.append)
    assert any("quantization_report.md" in m for m in read if m.startswith("Đang đọc"))
    assert any("QAT" in c.text for c in ctx.chunks)


def test_payload_contains_brief_project_and_course_sections(tmp_path: Path) -> None:
    ctx = build_project_context(_make_course(tmp_path / "course"), cache_dir=None)
    payload = AntigravityBridge(project_context=ctx, auto_focus=False).build_payload(
        "Tại sao nhóm lượng tử hóa INT8?"
    )
    assert "Tóm tắt đồ án của nhóm:" in payload
    assert "Nhóm đã làm" in payload
    assert "Kiến thức môn học" in payload
    assert "quantization_report.md" in payload
    assert "không bịa" in payload


def test_chunk_text_windows_long_text_with_overlap() -> None:
    text = ("Câu số một rất dài. " * 120).strip()
    pieces = chunk_text(text, size=300, overlap=50)
    assert len(pieces) > 1
    assert all(len(p) <= 300 for p in pieces)


def test_classify_kind() -> None:
    assert classify_kind("Video bài giảng kèm slide/Transcript/Buổi 1.txt") == "course"
    assert classify_kind("Tài liệu học tập/Chương 1.pptx") == "course"
    assert classify_kind("Đồ án/repo/README.md") == "project"


def test_multi_context_merges_folders_prefixes_sources_and_dedupes(tmp_path: Path) -> None:
    from src.project_context import build_multi_context

    course = _make_course(tmp_path / "course")
    drive = tmp_path / "Drive nhóm"
    drive.mkdir()
    (drive / "ket_qua_tren_bo.md").write_text(
        "# Đo trên bo\n\nESP32-S3 chạy INT8: Invoke 182 ms, arena 96 KB, soak test 30 phút không lỗi.\n",
        encoding="utf-8",
    )
    # same text as the course repo report: must be kept once
    (drive / "quantization_report.md").write_text(
        (course / "Đồ án" / "edgeai-repo" / "quantization_report.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    ctx = build_multi_context([course, drive], cache_dir=None)
    sources = [c.source for c in ctx.chunks]
    assert "Drive nhóm/ket_qua_tren_bo.md" in sources
    assert "course/Chương 3.docx" in sources
    assert not any(s.startswith("Drive nhóm/quantization_report") for s in sources)
    assert "Đề tài: Nhận diện biển báo" in ctx.brief

    done, _ = ctx.retrieve("Invoke trên bo ESP32-S3 mất bao nhiêu ms?")
    assert done[0].source == "Drive nhóm/ket_qua_tren_bo.md"


def test_zip_handoff_reports_are_indexed_but_labels_and_checksums_skipped(tmp_path: Path) -> None:
    root = tmp_path / "drive"
    root.mkdir()
    with zipfile.ZipFile(root / "roi_handoff.zip", "w") as z:
        z.writestr("roi_handoff/roi_int8_validation_report.md", "# Kiểm chứng INT8\n\nTop-1 INT8 trên bo đạt 68,09%, Invoke 182 ms.\n")
        z.writestr("roi_handoff/SHA256SUMS.txt", "abc123  model.tflite\n")
        z.writestr("roi_handoff/classes.txt", "cam_di_nguoc_chieu\n")
        z.writestr("roi_handoff/labels/test/img_001.txt", "0 0.5 0.5 0.1 0.1\n")
        z.writestr("roi_handoff/model.tflite", b"\x00" * 64)

    ctx = build_project_context(root, cache_dir=None)
    sources = {c.source for c in ctx.chunks}
    assert sources == {"roi_handoff.zip/roi_handoff/roi_int8_validation_report.md"}
    done, _ = ctx.retrieve("INT8 trên bo đạt Top-1 bao nhiêu?")
    assert "68,09%" in done[0].text


def test_hotwords_ignore_file_name_slugs_names_and_one_file_floods() -> None:
    from src.project_context import ContextChunk, rank_project_hotwords

    chunks = [
        # A 500-page regulation PDF: every page title repeats the file slug.
        ContextChunk(
            source="Docs/quy-chuan-ky-thuat-qcvn-41-2019-bgtvt-bao-hieu-duong-bo.pdf",
            kind="project",
            title=f"quy-chuan-ky-thuat-qcvn-41-2019-bgtvt-bao-hieu-duong-bo - trang {i}",
            text="Biển báo cấm theo quy chuẩn, nhóm Khang đề xuất. QCVN áp dụng.",
        )
        for i in range(500)
    ]
    for i in range(6):
        chunks.append(
            ContextChunk(
                source=f"Reports/week{i}.md",
                kind="project",
                title=f"Tuần {i}: Kết quả",
                text="Lượng tử hóa INT8 cho ESP32-S3 với TinyML, Top-1 của MobileNetV2 sau fine-tune. "
                "Thầy Khang hỏi về Chain-of thought. Drive lưu dữ liệu.",
            )
        )
    hot = rank_project_hotwords(chunks)
    for good in ("INT8", "ESP32-S3", "TinyML", "Top-1", "MobileNetV2", "fine-tune"):
        assert good in hot
    for bad in ("bgtvt-bao", "quy-chuan", "ky-thuat", "qcvn-41", "hieu-duong", "Khang", "Drive", "Chain-of"):
        assert bad not in hot
    assert "QCVN" not in hot  # only in one file of a 7-file folder


def test_hotwords_small_folder_keeps_single_file_terms() -> None:
    from src.project_context import ContextChunk, rank_project_hotwords

    chunks = [ContextChunk(source="notes.md", kind="course", title="LoRA", text="LoRA và RAG giảm hallucination, BM25.")]
    hot = rank_project_hotwords(chunks)
    assert {"LoRA", "RAG", "BM25"} <= set(hot)


def test_heading_only_chunk_brings_the_section_below() -> None:
    from src.project_context import ContextChunk, ProjectContext

    pc = ProjectContext(root="r", chunks=[
        ContextChunk("a.md", "project", "Đối chiếu INT8", "## Đối chiếu INT8"),
        ContextChunk("a.md", "project", "Bảng", "Macro-F1 giảm 2,84 pp. " * 10),
    ])
    assert "2,84" in pc.search("đối chiếu INT8", top_k=1)[0].text
