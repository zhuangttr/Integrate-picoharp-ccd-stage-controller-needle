from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.diagnostics.environment_checker import EnvironmentChecker


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="QD Single-Photon Finder 新規PC環境・ドライバ・実機疎通チェッカー"
    )
    parser.add_argument(
        "--probe-hw",
        action="store_true",
        help="接続中の実機（FC-401/SC-210/ThorCam/PicoHarp）へ安全な読み取り専用接続テストを実行",
    )
    parser.add_argument(
        "--write-config",
        type=Path,
        default=None,
        help="自動検出した COM ポート等を反映した設定 JSON を出力するパス（例: config.local.json）",
    )
    args = parser.parse_args()

    checker = EnvironmentChecker()
    report = checker.run_all(probe_hardware=args.probe_hw)
    print(report.format_text())

    if args.write_config is not None:
        out = checker.generate_recommended_config(report, args.write_config)
        print(f"推奨設定ファイルを出力しました: {out.resolve()}")

    return 1 if report.has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
