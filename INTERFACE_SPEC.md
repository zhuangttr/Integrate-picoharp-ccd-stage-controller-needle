# QD Single-Photon Finder — 共通インターフェース仕様 (INTERFACE_SPEC.md)

プロジェクトルート: `<repo-root>/qd_single_photon_finder`
Python 3.10+ (`PySide6`, `numpy`, `scipy`, `opencv-python`, `matplotlib`, `Pillow`, `pytest`, optional `pyserial`)

## 共有基盤（変更禁止・全サブエージェント共通でインポート）
- `src/models.py`: `HardwareError`, `SafetyInterlockError`, `EmergencyStopError`, `ExcitationMode`, `WorkflowPhase`, `SpotStatus`, `StagePoint`, `DispenseTarget`, `CalibrationModel`, `CameraFrame`, `StitchedMap`, `G2Result`, `AlignResult`, `ScatterSpot`, `WorkflowProgress`
- `src/config.py`: `StageConfig`, `DispenserConfig`, `CameraConfig`, `PicoHarpConfig`, `ScanAndAlignConfig`, `AppConfig`
- `src/sim_world.py`: `VirtualEmitter`, `VirtualSampleWorld`

---

## Subagent 1: `src/drivers/stage_fc401.py`, `src/drivers/dispenser_sc210.py`, `tests/test_drivers_motion.py`
- `src/drivers/__init__.py` も作成してよい（空でOK）。
- `StageFC401`:
  - `__init__(self, config: StageConfig, sim_world: VirtualSampleWorld | None = None, sim_time_scale: float = 0.01)`
  - `connect()`, `disconnect()`, `is_connected: bool`
  - `get_position_um() -> tuple[float, float]`
  - `move_abs_um(x_um: float, y_um: float, wait: bool = True, stop_event: threading.Event | None = None) -> tuple[float, float]`
    - ソフトリミット検証 (`HardwareError`), バックラッシュ補正対応, `sim_world` 同期。
    - `needle_retracted_checker: Callable[[], bool] | None` を登録でき、`False` の場合は `SafetyInterlockError` を送出！
  - `move_rel_um(dx_um: float, dy_um: float, wait: bool = True, stop_event: threading.Event | None = None) -> tuple[float, float]`
  - `home(stop_event: threading.Event | None = None) -> None`
  - `stop(emergency: bool = False) -> None`
  - `set_needle_interlock(checker: Callable[[], bool] | None) -> None`
  - `pyserial` は動的インポート（未インストールでもシミュレーションモードは完全動作）。
- `DispenserSC210`:
  - `__init__(self, config: DispenserConfig, sim_world: VirtualSampleWorld | None = None, sim_time_scale: float = 0.01)`
  - `connect()`, `disconnect()`, `is_connected: bool`, `needle_retracted: bool`
  - `retract_needle(stop_event: threading.Event | None = None) -> None`
  - `dispense_once(drop_um: float, dwell_ms: int, drops: int = 1, stop_event: threading.Event | None = None) -> None`
    - 実行中は `needle_retracted = False`、完了後 `finally` で確実に `retract` 試行。
    - シミュレーション時は `sim_world.add_dispensed_droplet(x, y)` を呼ぶ。
  - `stop(emergency: bool = False) -> None`

---

## Subagent 2: `src/drivers/thorcam.py`, `src/vision/scatter_stitcher.py`, `tests/test_vision_stitcher.py`
- `ThorCamDriver`:
  - `__init__(self, config: CameraConfig, calibration: CalibrationModel, sim_world: VirtualSampleWorld | None = None)`
  - `connect()`, `disconnect()`, `is_connected: bool`
  - `set_exposure_ms(exposure_ms: float) -> None`
  - `capture_frame(stage_x_um: float, stage_y_um: float) -> CameraFrame`
    - 実機時は `thorlabs_tsi_sdk` を動的インポート。未接続/シミュレーション時は `sim_world` のエミッタからリアルな 16-bit 散乱画像（ガウシアン散乱スポット＋背景＋ポアソン＆リードノイズ）を生成。
- `ScatterStitcher` (`src/vision/scatter_stitcher.py`):
  - `compute_tile_grid(x_min_um, x_max_um, y_min_um, y_max_um, calibration: CalibrationModel, overlap_ratio: float = 0.2) -> list[StagePoint]` (ジグザグ順)
  - `stitch_frames(frames: list[CameraFrame], calibration: CalibrationModel) -> StitchedMap`
    - 重なり領域をフェザーブレンディング（重み付き平均）でシームレス合成。
  - `detect_scatter_spots(stitched_map: StitchedMap, sigma_threshold: float = 5.0, min_separation_um: float = 3.0, max_spots: int = 50) -> list[ScatterSpot]`
    - 背景推定（中央値/MAD）→ DoG フィルタ → 局所極大 → サブピクセル重心/2Dガウシアンフィットで `ScatterSpot` を強度降順で返す。
  - `calibrate_affine_from_points(pixel_points: list[tuple[float, float]], stage_points: list[tuple[float, float]], laser_center_px: tuple[float, float], image_shape: tuple[int, int]) -> CalibrationModel`
    - 3点以上の対応点から最小二乗で 2x2 アフィン行列を算出。

---

## Subagent 3: `src/drivers/picoharp300.py`, `src/analysis/g2_analyzer.py`, `tests/test_picoharp_g2.py`
- `PicoHarp300Driver`:
  - `__init__(self, config: PicoHarpConfig, sim_world: VirtualSampleWorld | None = None, sim_time_scale: float = 0.02)`
  - `connect()`, `disconnect()`, `is_connected: bool`
  - `configure(resolution_ps: int | None = None, ch1_offset_ps: int | None = None) -> None` (常に `sync_divider = 1` / None を強制！)
  - `get_count_rates() -> tuple[float, float]` (`(ch0_cps, ch1_cps)`)
  - `acquire_histogram(duration_s: float, stop_event: threading.Event | None = None) -> tuple[np.ndarray, np.ndarray, float, float]`
    - 戻り値: `(tau_ns, counts, ch0_cps, ch1_cps)`。`tau_ns` は `ch1_offset_ps` を引いて **$\tau = 0$ が中心**になるようシフト済み。
  - 実機時は `phlib64.dll` を `ctypes.WinDLL` で動的ロード。シミュレーション時は `sim_world.sample_pl_at(*stage_pos)` に基づいて CW / Pulsed のポアソン統計つきヒストグラムを高速生成。
- `G2Analyzer` (`src/analysis/g2_analyzer.py`):
  - `analyze_histogram(tau_ns: np.ndarray, counts: np.ndarray, ch0_cps: float, ch1_cps: float, acquisition_time_s: float, excitation_mode: ExcitationMode = ExcitationMode.CW, pulse_period_ns: float = 12.5, single_photon_threshold: float = 0.50, early_reject_threshold: float = 0.72, confidence_z: float = 2.0) -> G2Result`
    - CW: 遠方ベースラインで正規化し $g^{(2)}(\tau) = 1 - A \exp(-|\tau - \tau_0| / \tau_{\text{life}})$ を非線形最小二乗フィットして $g^{(2)}(0)$ と標準誤差を算出。
    - Pulsed: 0次ピーク面積 / 隣接サイドピーク平均面積で $g^{(2)}(0)$ とポアソン誤差を算出。
    - `decision`:
      - 信頼区間上限 `g2_zero + z * err < single_photon_threshold` → `"single_photon"`
      - 信頼区間下限 `g2_zero - z * err > early_reject_threshold` → `"multi_photon"`
      - コインシデンス不足 → `"low_signal"` または `"inconclusive"`

---

## Subagent 4: `src/core/auto_align.py`, `src/core/workflow_engine.py`, `tests/test_workflow_core.py`
- `AutoAligner` (`src/core/auto_align.py`):
  - `align_spot(stage, picoharp, init_x_um: float, init_y_um: float, search_radius_um: float = 1.5, coarse_step_um: float = 0.25, fine_step_um: float = 0.05, min_signal_cps: float = 1500.0, stop_event: threading.Event | None = None) -> AlignResult`
  - 粗い 2D 十字/グリッド探索 → 50 nm 精度の X/Y 放物線補間微調心でカウント最大点へロック。
- `WorkflowEngine` (`src/core/workflow_engine.py`):
  - `__init__(self, config: AppConfig, stage, dispenser, camera, picoharp, session_store=None, on_progress: Callable[[WorkflowProgress], None] | None = None, on_map_updated: Callable[[StitchedMap, list[ScatterSpot]], None] | None = None, on_g2_updated: Callable[[ScatterSpot, G2Result], None] | None = None)`
  - `run_full_pipeline(wait_for_resume: Callable[[WorkflowPhase, str], bool] | None = None) -> tuple[StitchedMap, list[ScatterSpot]]`
    - Step 1: 滴下（`enable_dispense_step` 時）
    - Pause 1: 赤色レーザー切替待ち（`pause_for_red_laser` 時）
    - Step 2: タイル走査＆散乱ステッチマップ生成＋散乱スポット自動検出
    - Pause 2: 励起レーザー＋SPCM 切替待ち（`pause_for_excitation_laser` 時）
    - Step 3 & 4: 最短経路（最近傍法）で全候補を巡回 → `AutoAligner` → 早期打ち切り 2 段階 $g^{(2)}$ スクリーニング＆本測定 → チェックポイント保存
  - 各ステップ単独メソッドも提供: `run_dispense_only()`, `run_scatter_scan_only()`, `run_single_photon_search_only(spots)`
  - `request_stop(emergency: bool = False) -> None`: 即座に全機器を停止。
  - `order_spots_nearest_neighbor(spots: list[ScatterSpot], start_xy: tuple[float, float]) -> list[ScatterSpot]`

---

## Subagent 5: `src/io/map_renderer.py`, `src/io/session_store.py`, `tests/test_io_renderer.py`
- `render_annotated_map(stitched_map: StitchedMap, spots: list[ScatterSpot], output_path: Path, title: str = "QD Single-Photon Map") -> Path`
  - ステッチマップをグレースケール/インフェルノ背景で高解像度描画し、XY 座標軸 (µm)＋スケールバー付きで保存。
  - **単一光子源 (`SpotStatus.SINGLE_PHOTON`) には目立つ赤い印（赤丸＋十字クロスヘア＋`#ID g2(0)=0.xx` ラベル）を描画！**
  - 多光子・その他候補は控えめなシアン/グレーの小さい印で区別。
- `render_g2_plot(spot: ScatterSpot, g2: G2Result, output_path: Path) -> Path`
- `SessionStore` (`src/io/session_store.py`):
  - `__init__(self, output_root: Path, session_name: str | None = None)`
  - `save_stitched_map_async(stitched_map: StitchedMap, spots: list[ScatterSpot]) -> Future` (16-bit TIFF + 赤い印つき PNG)
  - `save_spot_result_async(spot: ScatterSpot, g2: G2Result | None) -> Future` (CSV + g2 PNG)
  - `save_summary_csv(spots: list[ScatterSpot]) -> Path` (`single_photon_candidates.csv` と `all_spots.csv`)
  - `save_checkpoint(spots: list[ScatterSpot], phase: WorkflowPhase) -> Path` / `load_checkpoint(path: Path) -> dict`
  - `flush(timeout: float = 10.0) -> None` / `close() -> None` (非同期 `ThreadPoolExecutor` を安全に完了)

---

## Subagent 6: `src/gui/` (`main_window.py`, `map_canvas.py`, `g2_canvas.py`, `control_panels.py`, `calibration_dialog.py`), `gui.py`, `main.py`, `tests/test_gui.py`
- PySide6 ベースのデスクトップアプリ。
- `MapCanvas`: つなぎ合わせ散乱マップ上に **赤い印（単一光子源）** をオーバーレイ表示。赤い印クリックで `spot_selected(spot_id)` シグナル発火＆その座標へワンクリック移動ボタン連動。
- `G2Canvas`: ライブ $g^{(2)}(\tau)$ ヒストグラム＋フィット曲線＋$g^{(2)}(0)=0.5$ 基準線。
- `MainWindow`:
  - 4 ステップ実行ボタン（全自動 / 各ステップ単体 / 一時停止再開）＋**常時押せる巨大赤い E-STOP ボタン**。
  - レーザー中心キャリブレーションダイアログ（`CalibrationDialog`）。
  - ワーカースレッド（`QThread`）で `WorkflowEngine` を実行し GUI フリーズゼロ。
- `gui.py`: GUI 起動エントリーポイント（`--sim` オプション対応）。
- `main.py`: CLI 起動エントリーポイント（`--sim` でヘッドレス全自動シミュレーション実行可能）。
