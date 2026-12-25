# AI エージェント・後継開発者向け引き継ぎガイド（AI Handoff Guide）

本ドキュメントは、別の開発者または AI コーディングエージェント（Antigravity / Cursor / Claude Code / Codex 等）がこのリポジトリを改造・機能追加・デバッグする際に、**最初に読むべき設計規約・依存関係・実機安全上の不変条件**をまとめたものです。

---

## 1. アーキテクチャと依存関係

```text
qd_single_photon_finder/
├── gui.py                                 # GUI エントリポイント（最小限に維持）
├── main.py                                # ヘッドレス CLI エントリポイント
├── check_environment.py                   # 新規PC環境・ドライバ診断 CLI
├── install.ps1 / setup_and_run.bat        # 新規 Windows PC 導入・起動スクリプト
├── src/
│   ├── models.py                          # 全モジュール共有のデータモデル・例外・CalibrationModel
│   ├── config.py                          # AppConfig / 各機器設定 dataclass（JSON 永続化）
│   ├── sim_world.py                       # 仮想光学系（単一光子/多光子/ダスト物理シミュレーション）
│   ├── drivers/                           # ハードウェア抽象化層（実機 + simulation=True 切替）
│   │   ├── stage_fc401.py                 #   FC-401 XY ステージ（小文字 RS-232C プロトコル）
│   │   ├── dispenser_sc210.py             #   SC-210 Z 軸ニードル（神津精機 STX プロトコル）
│   │   ├── thorcam.py                     #   ThorCam（TSI SDK + DCx uc480_64.dll フォールバック）
│   │   └── picoharp300.py                 #   PicoHarp 300（phlib64.dll TTTR T2 / Histogram）
│   ├── vision/                            # 画像校正・スティッチング・輝点検出
│   │   ├── auto_calibrator.py             #   エネルギー重み付け FFT 相互相関 + SVD 直交相似校正
│   │   └── scatter_stitcher.py            #   タイル計画・フェザリング合成・谷深さ統合輝点検出
│   ├── analysis/                          # 相関・フィッティング解析
│   │   ├── tttr_correlator.py             #   PicoHarp T2 PTU/FIFO 両側 g(2)(τ) 相関器
│   │   └── g2_analyzer.py                 #   CW/Pulsed g(2)(0) フィット＆単一光子判定
│   ├── core/                              # ワークフロー制御層（GUI 非依存）
│   │   ├── auto_align.py                  #   50 nm 粗調・微調カウントレート最大化アライナ
│   │   └── workflow_engine.py             #   4 ステップ探索オーケストレータ
│   ├── io/                                # 出力・セッション管理
│   │   ├── map_renderer.py                #   赤丸＋十字マーカー付き高解像度 PNG レンダラ
│   │   └── session_store.py               #   非同期セッション保存（CSV/PNG/TIF/checkpoint）
│   ├── diagnostics/
│   │   └── environment_checker.py         #   新規PC環境・DLL・COM・USB PnP 診断クラス
│   └── gui/                               # PySide6 デスクトップ UI（ビジネスロジックを持たない）
│       ├── main_window.py                 #   メイン画面・ワーカー管理（Workflow / AutoCal / StageMove）
│       ├── control_panels.py              #   4 タブ操作パネル・E-STOP・COM 自動追従
│       ├── stage_jog_panel.py             #   手動ジョグ・絶対移動・角 A/B 座標範囲登録
│       ├── camera_preview_panel.py        #   ThorCam 生画像／処理画像ライブプレビュー
│       ├── map_canvas.py                  #   インタラクティブ散乱マップ（Click-to-Move）
│       ├── g2_canvas.py                   #   リアルタイム g(2)(τ) プロット
│       └── calibration_dialog.py          #   手動レーザー中心・アフィン行列編集ダイアログ
└── tests/                                 # オフスクリーン自動テスト（25+ 件）
```

### 依存の向き（厳守）
`models` / `config` ← `drivers` / `vision` / `analysis` / `diagnostics` ← `core` / `io` ← `gui` / エントリポイント  
**GUI 層から下の層への逆依存は禁止**（`core` / `drivers` / `vision` はヘッドレス CLI と `pytest` で単独動作する必要があります）。

---

## 2. 絶対に壊してはならない実機・安全不変条件（Invariants）

改造時に以下を破ると、実機破壊・プロトコル停止・偽陽性判定が発生します。

1. **FC-401 シリアルプロトコル (`src/drivers/stage_fc401.py`)**
   - コマンドは **必ず小文字**（`q:`, `a:w+p<x>+p<y>`, `g`, `l:`, `h:`）。大文字（`Q:`, `A:W`, `G:`, `MODE:REMOTE`）を送ると実機が `COMMAND ER` になる。
   - `a:w`, `g`, `l:` 送信後は応答読み取りを待たない（`expect_reply=False`）。
   - `a:w` 送信後に `q:` で `parts[2] == 'K'` を確認してから `g` を送る順序を維持すること（`q:` で目標値は消えないことを実機検証済み）。
   - **ライブカメラ表示タイマー (`MainWindow._on_live_timer_tick`) から FC-401 へ `q:` を送らないこと**（9600 bps 競合・`COMMAND ER` 防止）。
   - デフォルト分解能 **`um_per_pulse = 0.01`**（10 nm/pulse、10x 対物＋`5.2 µm/px` 実測確定値）とソフトリミット **`±15000 µm`** は、別ステージへ換装する場合を除き勝手に `0.05` 等へ戻さないこと。
   - **FC-401 の `a:w` 最小指令刻みは `5 パルス (= 50 nm)`**: 5 の倍数でないパルス（例: `+p1`, `-p1467011`）を送ると実機が `COMMAND ER (1)` を返すため、`StageFC401._um_to_pulses()` で必ず `pulse_quantum`（`0.01 µm/pulse` 時 `5` パルス）の倍数へ量子化すること。

2. **SC-210 ニードル退避インターロック (`src/drivers/dispenser_sc210.py`, `src/drivers/stage_fc401.py`)**
   - プロトコルは神津精機 STX (`\x02`) フレーム・`38400 bps`・`0.25 µm/pulse`。
   - XY ステージ移動前には必ず `needle_retracted == True` を検証すること。`connect()` 時に Z 軸を勝手に動かしてはならない。

3. **PicoHarp 300 コインシデンス設定 (`src/drivers/picoharp300.py`)**
   - **`Sync Divider = 1 (None)` を常に強制**すること（ランダム光子入力で分周すると $g^{(2)}(0)$ が破綻する）。

4. **座標変換規約 (`src/models.py`, `src/vision/`)**
   - `X_world = S_stage + M @ (P_pixel - P_laser)`。
   - `AutoPixelCalibrator` では `dS = -M @ dP`（符号反転に注意）かつ、SVD による直交相似射影と暗背景ノイズ抑圧・`(0,0)` 静止ピーク除外を維持すること。

5. **実機デバッグ時の安全ルール**
   - AI エージェントが実機 `COM` を直接プローブする際は、**必ず事前に GUI (`gui.py`) が閉じていることを確認**し、コマンド文法検証には **`g` を送らず（非移動）** 行うこと。
   - ディスペンサー Z 軸の下降（`dispense_once`）や 50 µm を超える盲目的な XY 移動をユーザー確認なしに実行しないこと。

---

## 3. 改造パターン別：編集箇所ガイド

| やりたい改造 | 主な編集対象ファイル | 注意点 |
| :--- | :--- | :--- |
| 対物倍率（例: 20x/50x）や別カメラ対応 | `src/config.py`, `src/drivers/thorcam.py` | ライブ校正 (`AutoPixelCalibrator`) が自動で `µm/px` を求めるため、初期 `cal_step_um` のみ視野の 3〜10% 目安に調整 |
| 輝点検出アルゴリズムの改良（例: ファイバー軸マスク追加） | `src/vision/scatter_stitcher.py` (`detect_scatter_spots`) | 飽和ブロブ統合の谷深さ判定と `tests/test_vision_stitcher.py` の全 4 テスト維持 |
| $g^{(2)}$ フィットモデル・判定基準の変更 | `src/analysis/g2_analyzer.py`, `src/config.py` | `inconclusive` を `SINGLE_PHOTON` に昇格させないこと |
| 新しい GUI パネル・操作追加 | `src/gui/` へ単一責務 Widget を追加し `main_window.py` で接続 | 長時間 I/O は必ず `QThread` ワーカー化し、E-STOP 停止イベントを伝播させること |
| 新規ハードウェア（別ステージ/別 TCSPC）への差し替え | `src/drivers/` に同インターフェースのドライバを追加 | `simulation=True` 実装を同梱し、`WorkflowEngine` の公開メソッド契約を維持 |

---

## 4. 変更後の必須検証手順

コードを修正したら、必ず以下をオフスクリーンで実行して全テスト通過を確認してからコミットしてください。

```powershell
# 全自動テスト一式（26+ 件）
.\setup_and_run.bat --test

# 環境・ドライバ自己診断
.\setup_and_run.bat --check

# シミュレーション GUI 起動確認
.\setup_and_run.bat --sim
```
