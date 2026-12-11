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
        with cand_csv.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 1
        assert int(rows[0]["spot_id"]) == 1

        loaded = SessionStore.load_checkpoint(ckpt)
        assert loaded["single_photon_count"] == 1
        assert loaded["phase"] == "completed"

        with Image.open(store.maps_dir / "stitched_map.tif") as im:
            assert im.size == (240, 200)
