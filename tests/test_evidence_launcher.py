"""Tests for matching a question to an evidence item and opening it with the answer."""

import json
from pathlib import Path

from src.antigravity_bridge import AntigravityBridge
from src.evidence_launcher import EvidenceCatalog, find_evidence_folder, fold
from src.web_server import RealtimeQAController

MO_PY = '''MUC = {
    "01": dict(ten="Kích thước mô hình trước và sau INT8", tinh=None,
               dong=[("a.json", "x")]),
    "04": dict(ten="Ma trận nhầm lẫn FP32 và INT8", mo=["b.png"]),
    "07": dict(ten="Code lượng tử hóa INT8 và tham số scale, zero-point",
               dong=[("q.py", "def")]),
    "23": dict(ten="Chạy liên tục 30 phút", dong=[]),
}
'''


def make_folder(tmp_path: Path) -> Path:
    root = tmp_path / "Mở nhanh khi thầy hỏi"
    (root / "_he_thong").mkdir(parents=True)
    (root / "_he_thong" / "mo.py").write_text(MO_PY, encoding="utf-8")
    (root / "_he_thong" / "tu_khoa.json").write_text(
        json.dumps({"07": ["lượng tử hóa", "zero point"], "23": ["soak test"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    part = root / "1 Phần của anh"
    part.mkdir()
    (part / "04 Ma trận nhầm lẫn.bat").write_text("@echo off\n", encoding="utf-8")
    return root


def test_fold_strips_vietnamese_marks() -> None:
    assert fold("Lượng tử hóa ĐỘ") == "luong tu hoa do"


def test_load_reads_titles_bats_and_keywords(tmp_path: Path) -> None:
    cat = EvidenceCatalog.load(make_folder(tmp_path))
    assert [i.code for i in cat.items] == ["01", "04", "07", "23"]
    assert cat.get("4").bat_path is not None
    assert "soak test" in cat.get("23").keywords


def test_best_picks_clear_item_and_skips_unrelated_question(tmp_path: Path) -> None:
    cat = EvidenceCatalog.load(make_folder(tmp_path))
    assert cat.best("Em mở ma trận nhầm lẫn cho thầy xem").item.code == "04"
    # Typed without diacritics, the way STT sometimes hears it.
    assert cat.best("code luong tu hoa, zero point lay o dau").item.code == "07"
    assert cat.best("Tại sao nhóm chọn đề tài này?") is None


def test_find_evidence_folder_inside_course_folder(tmp_path: Path) -> None:
    root = make_folder(tmp_path)
    assert find_evidence_folder([str(tmp_path)]) == root
    assert find_evidence_folder([str(tmp_path / "missing")]) is None


def test_payload_names_the_open_evidence() -> None:
    bridge = AntigravityBridge(auto_focus=False)
    payload = bridge.build_payload("Ma trận nhầm lẫn?", evidence_title="mục 04 - Ma trận nhầm lẫn")
    assert "Bằng chứng đang được mở trên màn hình cho thầy xem: mục 04 - Ma trận nhầm lẫn." in payload
    assert "Bằng chứng đang" not in bridge.build_payload("Ma trận nhầm lẫn?")


def test_send_opens_matching_evidence_after_dispatch(tmp_path: Path, monkeypatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr(EvidenceCatalog, "open", lambda self, code: opened.append(code) or f"{code} x")
    ctrl = RealtimeQAController(
        auto_focus=False, recent_context_file=tmp_path / "r.json", evidence_dir=str(make_folder(tmp_path))
    )

    dry = ctrl.send_to_antigravity("Em mở ma trận nhầm lẫn cho thầy xem", dry_run=True)
    assert opened == [] and "Bằng chứng đang" not in dry["payload"]
    assert dry["state"]["evidence"]["suggestions"][0]["code"] == "04"

    res = ctrl.send_to_antigravity("Em mở ma trận nhầm lẫn cho thầy xem")
    assert opened == ["04"]
    assert "mục 04" in res["payload"]

    ctrl.auto_open_evidence = False
    ctrl.send_to_antigravity("Em mở ma trận nhầm lẫn cho thầy xem")
    assert opened == ["04"]
