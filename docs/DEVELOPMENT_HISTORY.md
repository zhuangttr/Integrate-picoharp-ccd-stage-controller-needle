# 開発の系譜・実機検証知見ログ（Development History）

本ドキュメントは、3 つの独立した実験用アプリ（自動塗布・散乱画像撮影・PicoHarp 単一光子測定）を 1 つの統合デスクトップ／CLI アプリ `QD Single-Photon Finder` へ統合し、実機 4 台同時稼働とナノファイバー上の広域単一光子探索を実現するまでの開発履歴・実測事実・設計判断の根拠を記録したものです。

別の開発者や AI エージェントが今後改造する際、**「なぜこの実装になっているか（過去に踏んだ罠と回避策）」** を即座に把握できるようにまとめています。

---

## 対象ハードウェア実機構成（検証済み）

| 機器 | 実機モデル | 接続・通信方式 | 実測仕様・ドライバ |
| :--- | :--- | :--- | :--- |
| XY ステージ | Sigma Tech / Sigma Koki **FC-401** | RS-232C (`ATEN UC232A` `VID_0557&PID_2008`, `9600 bps`, 8N1, `rtscts=False`) | **実測 `0.01 µm/pulse` (`10 nm/pulse`)**, ソフトリミット `±15000 µm` (`SoftWareJoyStick.spr` 準拠) |
| Z 軸ディスペンサー | 神津精機 **SC-210** | RS-232C (`Corega CG-USBRS232R` `VID_07AA&PID_002A`, `38400 bps`, 8N1) | STX (`\x02`) フレーム、タブ区切り応答、`0.25 µm/pulse` |
| 散乱光カメラ | Thorlabs **DCC1545M** (DCx CMOS) | USB (**PC 本体へ直結必須**) | `1280×1024` 8-bit、画素ピッチ `5.2 µm`、`uc480_64.dll` バックエンド |
| TCSPC | PicoQuant **PicoHarp 300** | USB (`PQUSB`) | `phlib64.dll` v3.0 + Win11 対応 `pqusb64.sys`、TTTR **T2 モード** (`Sync Divider = 1` 強制) |

---

## Phase 1: 初期統合アプリのコード監査と解析バグ修正

3 アプリ統合直後の初期版を全面監査し、シミュレーションおよび実機運用に致命的な不具合を修正しました。

1. **`g(2)` 判定の偽陽性防止 (`src/analysis/g2_analyzer.py`)**
   - 統計不足（`inconclusive`）の結果が単一光子源（`is_single_photon=True`）に誤昇格する経路を遮断。
   - 短寿命 QD に対して 3 パラメータフィットが発散した場合の 2 パラメータ固定 `tau0` フォールバックを追加。
2. **PicoHarp 300 TTTR T2 相関の厳密化 (`src/analysis/tttr_correlator.py`, `src/drivers/picoharp300.py`)**
   - `ctypes` 呼び出しに明示的 `argtypes` / `restype` を付与し 64-bit ポインタ破壊を防止。
   - `PH_Calibrate()`、`PH_FLAG_FIFOFULL` 安全中断、`t2_offset_ps` 遅延補正、`Sync Divider = 1 (None)` 強制を実装。
   - PTU レコード種別 `0x00010203` の検証を追加。
3. **非同期保存のスレッド安全性 (`src/io/session_store.py`)**
   - バックグラウンド画像保存時にスポット一覧が更新されて競合しないようディープコピー化。

---

## Phase 2: 日本語 GUI 刷新と安全設計

- 初心者・他メンバーでも迷わず操作できるよう、GUI を **4 ステップ進捗バー＋KPI カード＋常時表示の赤色 E-STOP（ラッチ＆停止解除ボタン付き）** 構成へ刷新（`src/gui/main_window.py`, `src/gui/control_panels.py`）。
- 全機器一括のシミュレーション切替に加え、**機器別の実機／仮想の個別切替**、**各機器 疎通診断ボタン**、**COM ポート自動検出** を導入。

---

## Phase 3: 実機 4 台の接続トラブルシュートとプロトコル実測書き直し

シミュレーションでは正常でも実機で動作しなかった原因を 1 台ずつ実測特定し、ドライバを実機仕様へ書き直しました。

### 3.1 USB トポロジー（パッシブハブの電力・帯域競合）
- **現象**: パッシブ USB ハブへ 4 機器すべてを接続すると `Port Reset Failed` が発生。
- **対策**: 帯域・消費電力の大きい **ThorCam (`DCC1545M`) のみ PC 本体へ直結**し、ハブ側に FC-401 / SC-210 / PicoHarp 300 を配置することで 4 台同時稼働が安定。

### 3.2 ThorCam (`DCC1545M`) — DCx バックエンド実装と転送リトライ
- **現象**: 当初実装されていた Thorlabs TSI SDK (`thorlabs_tsi_sdk`) は 0 台を返却。実機は旧 DCx シリーズ（`DCC1545M`, `VID_1409&PID_1545`）だった。
- **対策**: [src/drivers/thorcam.py](../src/drivers/thorcam.py) に `uc480_64.dll` フォールバックバックエンドを実装し、実機解像度（`1280×1024`）を `CalibrationModel` へ自動同期。さらに `is_FreezeVideo` の一時的な USB 転送エラー（`code=178 = IS_TRANSFER_ERROR`）に対し 3 回リトライ（60 ms 間隔）を追加。

### 3.3 SC-210（神津精機 Z 軸ディスペンサー）
- **現象**: 当初 Sigma Koki コマンドを送っていたため `E\tSYS\t1` が返却。また Windows で Corega `CG-USBRS232R` (`VID_07AA&PID_002A`) が Error 28（ドライバ未導入）だった。
- **対策**:
  - Windows DriverStore 内の互換 Prolific ドライバを割り当てて COM ポート化。
  - [src/drivers/dispenser_sc210.py](../src/drivers/dispenser_sc210.py) を神津精機 SC-210 プロトコル（STX `\x02` + ASCII + `\r\n`、`38400 bps`、`0.25 µm/pulse`、`IDN` / `STR1/1` / `WTB1/9/...` / `OSC1/2/...` / `ORG1/1/...` / `STP0/0`）へ全面書き直し。
  - `connect()` 時は読み取り専用ハンドシェイクのみ行い、不用意な Z 駆動を禁止。ニードル退避完了が確認できない限り XY ステージのインターロックを解除しない設計を徹底。

### 3.4 PicoHarp 300（Windows 11 ドライバ問題）
- **現象**: 旧ドライバでは Error 28 → Windows 11 メモリ整合性（HVCI）により Error 39（`0xC0E90002`）でロード失敗。
- **対策**: Windows セキュリティの **メモリ整合性を OFF** にし、PicoQuant 公式の **Updated Windows Driver**（`pqusb64.sys`）と `PicoHarp 300 v3.0` (`phlib64.dll`) を導入して T2 測定を実機検証。

### 3.5 FC-401（Sigma Tech / Sigma Koki XY ステージ）— 最大のハマりどころ
実機および添付ソフト `SoftWareJoyStick.exe` / `SoftWareJoyStick.spr` の解析・実機プローブにより、以下の重要仕様が判明しました。

1. **大文字コマンドは `COMMAND ER` になる**
   - `Q:` / `MODE:REMOTE` / `G:` / `A:W...` は実機で `COMMAND ER` になる。
   - 実機プロトコルは **小文字**: `q:`, `a:w+p<x>+p<y>`, `g`, `h:`, `l:`。
   - `a:w`, `g`, `l:` はシリアル応答を返さない（`b""`）。状態確認は `q:` の 7 フィールド応答（`X, Y, cmd_status(K|1), X_st(K|M|L|E), Y_st(K|M|L|E), err_code(0000), ready(R|B)`）で行う。
2. **分解能は `0.05 µm/pulse` ではなく `0.01 µm/pulse` (`10 nm/pulse`)**
   - 対物レンズ **10x** + `DCC1545M` (`5.2 µm/px`) の理論スケールは `0.52 µm/px`（1 視野 `665.6 × 532.5 µm`）。
   - 実機自動校正（`800 pulses` で `15.48 px` シフト）より `15.48 × 0.52 / 800 = 0.01006 µm/pulse` と確定。`SoftWareJoyStick.exe` 内の定数 `100,000 pulses/mm` とも一致。
   - 当初 `0.05 µm/pulse` だったため、視野表示が 5 倍に水増しされ、ソフトリミット `±15000 µm` も実寸 `±3 mm` で頭打ちになっていた。`0.01 µm/pulse` へ修正した結果、実測自動校正で **`0.5167 µm/px`（1 視野 `661.3 × 529.1 µm`）** と理論値に 0.6% 精度で一致。
3. **残留 `COMMAND ER (1)` と `a:w → q: → g` 検証プロトコル**
   - `ATEN UC232A` のポートオープン直後や本体 `LOCAL → REMOTE` 切替直後に `status=1`（`COMMAND ER`）が 1 回残留する挙動を実機で確認。
   - `q:` を 1 回送ると `1` がクリアされ、さらに **`a:w...` と `g` の間に `q:` を挟んでも目標レジスタが保持される** ことを実機検証。
   - [src/drivers/stage_fc401.py](../src/drivers/stage_fc401.py) に、接続時ウォームアップクリア・全命令間休止 (`600 ms` 標準、GUI で `50〜5000 ms` 変更可)・`a:w` 送信後の `q:` 受理確認（`K`）・最大 3 回リトライ・COM 番号変動時のアダプタ名自動追従を実装し、`-2669.35 〜 +669.35 µm` の 7 タイル連続実機移動をエラー 0 で完走させた。

---

## Phase 4: 視覚アルゴリズム・広域スキャン・手動操作の改善

1. **ゴースト重複検出（実物 2 点 → 4 点誤検出）と平行四辺形歪みの解消 (`src/vision/auto_calibrator.py`, `src/vision/scatter_stitcher.py`)**
   - 従来の `cv2.phaseCorrelate` は位相白色化により暗背景ノイズを増幅し、疎な輝点画像で誤相関・10:1 の歪みを引き起こしていた。
   - **改善後**: 広幅ガウス背景除去 → 暗背景ノイズ床（`3.5 σ_MAD`）抑圧 → 非白色化エネルギー重み付け FFT 相互相関 → `(0,0)` 静止固定パターンピーク除外 → SVD による直交相似行列射影へ置換。強い固定パターンノイズ上の微弱輝点（35 ADU）でも相関 `0.986` を達成。
   - 隣接 1 画面ずつ隙間なく撮る `compute_adjacent_tile_grid`（`center`/`right`/`left` 展開対応）と、オーバーラップ領域の微調整レジストレーションを追加。
2. **飽和ブロブの多重分裂防止 (`src/vision/scatter_stitcher.py`)**
   - 径 100 px 級の飽和輝点内部が 14〜20 個の候補点に分裂していた問題に対し、ピーク間直線プロファイルの谷深さ判定（45% 以上の谷がない近接ピークを同一ブロブとして統合）を導入。
3. **ライブカメラプレビュー＆手動ステージ操作 (`src/gui/camera_preview_panel.py`, `src/gui/stage_jog_panel.py`)**
   - 生画像と背景除去後（処理画像）の切替・1 枚撮影・350 ms ライブ表示・露光即時調整・十字レーザー中心ガイドを追加。
   - 非同期 `StageMoveWorker` による十字ジョグ・絶対座標移動・現在地からの角 A/B 座標スキャン範囲登録を実装（ライブ映像と E-STOP を止めずに手動操作可能）。
