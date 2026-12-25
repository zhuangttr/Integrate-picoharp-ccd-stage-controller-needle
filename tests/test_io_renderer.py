from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from src.io.map_renderer import render_annotated_map, render_g2_plot
from src.io.session_store import SessionStore
from src.models import ExcitationMode, G2Result, ScatterSpot, SpotStatus, StitchedMap, WorkflowPhase


def _sample_data() -> tuple[StitchedMap, list[ScatterSpot]]:
    img = np.full((200, 240), 400, dtype=np.uint16)
    img[95:105, 115:125] = 22000
    stitched = StitchedMap(img, -20.0, 100.0, -20.0, 80.0, 0.5, tile_count=4)
    tau = np.linspace(-30.0, 30.0, 121)
    fit = 1.0 - 0.88 * np.exp(-np.abs(tau) / 3.5)
    g2_sp = G2Result(tau, fit, fit, 0.12, 0.03, 3.5, True, "single_photon", 15.0, 2500, 25000.0, 24000.0, ExcitationMode.CW)
    g2_mp = G2Result(tau, np.ones_like(tau), np.ones_like(tau), 0.96, 0.04, 3.0, False, "multi_photon", 3.0, 1200, 30000.0, 31000.0, ExcitationMode.CW)
    spots = [
        ScatterSpot(1, 10.0, 20.0, 60.0, 80.0, 22000.0, 2.5, SpotStatus.SINGLE_PHOTON, 10.1, 20.05, 49000.0, g2_sp),
        ScatterSpot(2, 60.0, 40.0, 160.0, 120.0, 26000.0, 3.0, SpotStatus.MULTI_PHOTON, 60.0, 40.0, 61000.0, g2_mp),
        ScatterSpot(3, 80.0, 10.0, 200.0, 60.0, 18000.0, 2.1, SpotStatus.LOW_SIGNAL),
    ]
    return stitched, spots


def test_render_and_session_store(tmp_path: Path) -> None:
    stitched, spots = _sample_data()

    map_png = render_annotated_map(stitched, spots, tmp_path / "map.png")
    assert map_png.exists() and map_png.stat().st_size > 1000

    g2_png = render_g2_plot(spots[0], spots[0].g2_result, tmp_path / "g2.png")  # type: ignore[arg-type]
    assert g2_png.exists() and g2_png.stat().st_size > 1000

    with SessionStore(tmp_path / "sessions", session_name="test_run") as store:
        store.save_stitched_map_async(stitched, spots)
        store.save_spot_result_async(spots[0], spots[0].g2_result)
        cand_csv = store.save_summary_csv(spots)
        ckpt = store.save_checkpoint(spots, WorkflowPhase.COMPLETED)
        store.flush(timeout=15.0)

        assert (store.maps_dir / "stitched_map.tif").exists()
        assert (store.maps_dir / "annotated_single_photon_map.png").exists()
        assert (store.spots_dir / "spot_001_g2.csv").exists()
        assert (store.spots_dir / "spot_001_g2.png").exists()
        assert cand_csv.exists()
        with cand_csv.open("r", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 1
        assert int(rows[0]["spot_id"]) == 1

        loaded = SessionStore.load_checkpoint(ckpt)
        assert loaded["single_photon_count"] == 1
        assert loaded["phase"] == "completed"

        with Image.open(store.maps_dir / "stitched_map.tif") as im:
            assert im.size == (240, 200)


def test_unicode_tiff_save_and_unique_sessions_and_checkpoint_concurrency(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    jp_root = tmp_path / "データ_日本語"
    jp_root.mkdir()
    img = np.arange(16 * 16, dtype=np.uint16).reshape(16, 16) * 100
    stitched = StitchedMap(img, 0.0, 15.0, 0.0, 15.0, 1.0, tile_count=1)
    spots = [ScatterSpot(1, 5.0, 5.0, 5.0, 5.0, 5000.0, 1.2, SpotStatus.DETECTED, notes="テスト")]

    with SessionStore(jp_root) as s1, SessionStore(jp_root) as s2:
        assert s1.session_dir != s2.session_dir
        s1.save_stitched_map_async(stitched, spots)
        s1.save_summary_csv(spots)
        s1.flush(timeout=15.0)

        tif_path = s1.maps_dir / "stitched_map.tif"
        assert tif_path.is_file()
        # Ensure no mojibake sibling leaked into jp_root and unused s2 stayed uncreated
        assert not s2.session_dir.exists()
        assert set(p.name for p in jp_root.iterdir()) == {s1.session_dir.name}
        with Image.open(tif_path) as im:
            assert np.array_equal(np.asarray(im), img)

        with (s1.session_dir / "all_spots.csv").open("r", encoding="utf-8-sig", newline="") as fh:
            raw_bytes = (s1.session_dir / "all_spots.csv").read_bytes()
            assert raw_bytes.startswith(b"\xef\xbb\xbf")
            rows = list(csv.DictReader(fh))
        assert rows[0]["notes"] == "テスト"

        def _write_ckpts(_: int) -> None:
            for _i in range(25):
                s1.save_checkpoint(spots, WorkflowPhase.G2_SCREENING)

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_write_ckpts, range(4)))
        assert SessionStore.load_checkpoint(s1.session_dir / "checkpoint.json")["spot_count"] == 1


def test_lazy_session_dirs_error_log_and_sparse_dark_contrast(tmp_path: Path) -> None:
    from src.io.map_renderer import compute_display_contrast_bounds

    # Empty SessionStore must NOT create any directories on disk
    with SessionStore(tmp_path, session_name="unused_session") as s_empty:
        assert not s_empty.session_dir.exists()
    assert not (tmp_path / "unused_session").exists()

    # save_error_log lazily creates session_dir and persists error details
    with SessionStore(tmp_path, session_name="failed_session") as s_err:
        err_path = s_err.save_error_log("RuntimeError: dark frame", phase=WorkflowPhase.SCATTER_SCANNING)
        assert err_path.is_file()
        text = err_path.read_text(encoding="utf-8")
        assert "dark frame" in text and "scatter_scanning" in text

    # Contrast bounds prevent 8-bit dark-field whiteout (both pure dark max=3 and sparse max=255)
    dark = np.full((256, 256), 1, dtype=np.uint16)
    dark[10, 10] = 3
    vmin_d, vmax_d = compute_display_contrast_bounds(dark, bit_depth=8)
    assert vmax_d >= vmin_d + 16.0

    sparse = np.full((256, 512), 1, dtype=np.uint16)
    sparse[120:130, 100:110] = 255
    vmin_s, vmax_s = compute_display_contrast_bounds(sparse, bit_depth=8)
    assert vmin_s == 1.0 and vmax_s > 10.0 and (sparse >= vmax_s).mean() < 0.01

    # Wide-strip annotated map renders circular display-space markers without errors
    wide = StitchedMap(np.full((128, 1280), 1, dtype=np.uint16), 0.0, 640.0, 0.0, 64.0, 0.5, tile_count=2, bit_depth=8)
    sp = [ScatterSpot(1, 200.0, 32.0, 400.0, 64.0, 250.0, 2.0, SpotStatus.SINGLE_PHOTON)]
    out_png = render_annotated_map(wide, sp, tmp_path / "wide_strip.png")
    assert out_png.is_file() and out_png.stat().st_size > 1000
