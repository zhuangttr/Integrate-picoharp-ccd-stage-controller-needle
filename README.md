# QD Single-Photon Finder

量子ドット（QD）溶液の自動塗布から、赤色レーザー散乱光による広域スティッチングマッピング、励起レーザー中心への 50 nm 精密自動アライメント、PicoHarp 300 による $g^{(2)}(\tau)$ 高速単一光子スクリーニング、そして **単一光子源への赤いマーカー自動プロット** までを一貫して自動化する統合デスクトップ & CLI アプリケーションです。

実機 4 台（**FC-401 XY ステージ × SC-210 Z ディスペンサー × ThorCam DCC1545M × PicoHarp 300**）の同時制御、ライブカメラ映像確認、手動ステージ操作、および完全仮想シミュレーションモードに対応しています。

---

## ドキュメント一覧（引き継ぎ・AI 改造用）

- **[開発の系譜・実機検証知見ログ (`docs/DEVELOPMENT_HISTORY.md`)](docs/DEVELOPMENT_HISTORY.md)**  
  3 アプリ統合から実機 4 台同時稼働までの経緯、FC-401 小文字プロトコル・`10 nm/pulse` 実測根拠・Windows 11 ドライバ対策・ゴースト防止アルゴリズムの背景を記録。
- **[AI エージェント・後継開発者向け引き継ぎガイド (`docs/AI_HANDOFF_GUIDE.md`)](docs/AI_HANDOFF_GUIDE.md)**  
  依存グラフ、絶対に壊してはならない安全・通信不変条件、改造箇所早見表。
- **[インターフェース仕様書 (`INTERFACE_SPEC.md`)](INTERFACE_SPEC.md)**  
  データモデル・通信仕様・出力フォーマット詳細。

---

## 新しい PC への導入方法（Windows 10 / 11）

### 1. ワンコマンド導入（推奨）
Python 3.10 以上をインストールした Windows PC でリポジトリを clone 後、以下を実行すると **仮想環境 (`.venv`) 作成 → 依存パッケージ導入 → 環境・ドライバ診断 → 自動テスト検証** まで一括実行されます。

```powershell
git clone https://github.com/zhuangttr/Integrate-picoharp-ccd-stage-controller-needle.git
cd Integrate-picoharp-ccd-stage-controller-needle
.\install.ps1
```

バッチファイルから実行する場合：
```bat
setup_and_run.bat --install
```

### 2. 環境・実機ドライバ診断ツール
新規 PC での不足パッケージ・DLL・COM ポート・Windows ドライバ異常（Error 28 / 39）を自動チェックします。

```powershell
# パッケージ・DLL・COMポート・Windowsドライバ状態をチェック
.\setup_and_run.bat --check

# 実機を接続した状態で、安全な読み取り専用疎通チェックを実行（ステージ・ニードルは動かしません）
.\setup_and_run.bat --check-hw

# 自動検出した COM ポートを反映した初期設定ファイル（config.local.json）を生成
.\.venv\Scripts\python.exe check_environment.py --probe-hw --write-config config.local.json
```

---

## クイックスタート

```powershell
# 1. GUI アプリを実機／設定モードで起動
.\setup_and_run.bat

# 2. 実機なしでシミュレーションモード起動（初回動作確認におすすめ）
.\setup_and_run.bat --sim

# 3. 全自動テスト実行（PySide6 GUI・ドライバ・視覚校正・g(2)解析・E2E）
.\setup_and_run.bat --test

# 4. ヘッドレス CLI でシミュレーション探索を実行
.\setup_and_run.bat --cli
```

---

## 主な機能（4 タブ構成 GUI）

1. **「操作・結果」タブ**
   - 4 ステップ自動探索（① 自動塗布 → ② 赤色散乱スキャン → ③ 50 nm 自動調心 → ④ $g^{(2)}$ 単一光子判定）。
   - スキャン範囲の 2 方式切替：**「枚数指定（1 画面ずつ隣へ）」** および **「座標範囲（X/Y µm 直接入力・角 A/B 登録）」**。
   - **自動視野校正**: 3 枚の実写画像からエネルギー重み付け FFT 相関＋SVD 直交相似射影で実視野サイズ（`µm/px`）・回転・反転を自動算出。
   - 確定した単一光子源は赤丸＋十字・`#ID`・$g^{(2)}(0)$ で強調表示（マップクリックで該当位置へ移動可能）。
2. **「手動ステージ」タブ**
   - `1 / 10 / 50 / 200 / 500 / 1000 µm` 切替の十字ジョグ、絶対座標移動、現在座標読込、現在位置からの角 A/B スキャン範囲登録。
   - 非同期ワーカー実行のため、ライブカメラ映像を見ながら操作可能・E-STOP 常時有効。
3. **「📷 カメラ生画像 / 処理中」ビュー（画面右上タブ）**
   - **1 枚撮影**／**ライブ表示**、**生画像 ↔ 処理画像（背景除去＋ノイズ抑圧後）** 切替、オートコントラスト、露光 (`ms`) 即時変更、輝度統計表示。
   - 自動視野校正・散乱スキャン中の各フレームも逐次リアルタイム表示されます。
4. **「測定・解析」「接続・機器」タブ**
   - PicoHarp 300 の TTTR T2（推奨、`±600 ns` / `1 ns` ビン）および Histogram 切替、CW/Pulsed 切替（`Sync Divider = 1` は常時強制）。
   - 機器別の実機／仮想個別切替、COM ポート自動追従（ATEN→FC-401、Prolific/Corega→SC-210）、FC-401 分解能 (`µm/pulse`)・ソフトリミット・命令間隔の調整、各機器疎通診断。

---

## 実機ドライバ導入チェックリスト（新規 PC 向け）

1. **USB 接続構成**: 帯域競合（`Port Reset Failed`）防止のため、**ThorCam のみ PC 本体 USB へ直結**し、FC-401 / SC-210 / PicoHarp 300 をハブへ接続してください。
2. **FC-401 XY ステージ**
   - 前面パネルを **`RS-232C`（REMOTE）** に設定。
   - `ATEN USB to Serial Bridge` ドライバを導入（ボーレート `9600 bps`、標準分解能 `0.0100 µm/pulse`、ソフトリミット `±15000 µm`）。
3. **SC-210 Z 軸ディスペンサー**
   - USB-RS232 アダプタ（Corega `CG-USBRS232R` 等）に互換 Prolific ドライバを導入（ボーレート `38400 bps`）。
   - 未接続で探索のみ行う場合は「接続・機器」タブの「SC-210 を有効化」チェックを外せます。
4. **ThorCam カメラ**
   - Thorlabs 公式 **ThorCam / DCx Camera Software**（`uc480_64.dll`）を導入。TSI 系カメラを使う場合は `Scientific_Camera_Interfaces.zip` 内の `thorlabs_tsi_sdk` を導入（`install.ps1` が自動検出します）。
5. **PicoHarp 300**
   - PicoQuant 公式 **PicoHarp 300 ソフトウェア v3.0**（`phlib64.dll`）を導入。
   - **Windows 11 で Error 39 (`0xC0E90002`) が出る場合**: Windows セキュリティ → デバイスセキュリティ → コア分離 → **メモリ整合性を OFF**（再起動）し、PicoQuant 公式の **Updated Windows Driver** を適用してください。

---

## 出力ファイル構成

セッションごとに `sessions/session_YYYYMMDD_HHMMSS/` が自動作成されます（`.gitignore` で Git 追跡外に設定済み）。

- `maps/annotated_single_photon_map.png` — 単一光子源に赤マーカーが付いた高解像度マップ
- `maps/stitched_map.tif` — 16-bit 広域散乱スティッチ画像
- `single_photon_candidates.csv` / `all_spots.csv` — 検出スポット座標・カウントレート・$g^{(2)}(0)$ 一覧
- `spots/spot_XXX_g2.csv` / `spot_XXX_g2.png` — 各スポットの $g^{(2)}(\tau)$ データとフィットグラフ
- `checkpoint.json` — セッションチェックポイント
