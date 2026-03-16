"""Apply fast local settings to a Pokemon Showdown config.js file."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

BEGIN_MARKER = "// ALPHAMON_FAST_MODE_BEGIN"
END_MARKER = "// ALPHAMON_FAST_MODE_END"


def _recommended_workers() -> int:
    cpu = os.cpu_count() or 2
    return max(2, cpu // 2)


def _make_block(workers: int) -> str:
    return (
        f"{BEGIN_MARKER}\n"
        "// AlphaMon local RL throughput tuning.\n"
        "exports.nothrottle = true;\n"
        "exports.noipchecks = true;\n"
        "exports.subprocesses = Object.assign({}, exports.subprocesses || {}, {\n"
        f"  simulator: {workers},\n"
        "});\n"
        f"{END_MARKER}\n"
    )


def _upsert_fast_block(config_path: Path, workers: int) -> None:
    if config_path.exists():
        content = config_path.read_text(encoding="utf-8")
    else:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        content = ""

    block = _make_block(workers)

    start_idx = content.find(BEGIN_MARKER)
    end_idx = content.find(END_MARKER)
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        end_idx = end_idx + len(END_MARKER)
        while end_idx < len(content) and content[end_idx] in "\r\n":
            end_idx += 1
        content = content[:start_idx] + block + content[end_idx:]
    else:
        if content and not content.endswith("\n"):
            content += "\n"
        content += "\n" + block

    config_path.write_text(content, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Configure local Showdown for faster RL")
    parser.add_argument(
        "--showdown-dir",
        type=str,
        default="showdown_server/pokemon-showdown",
        help="Path to the pokemon-showdown directory.",
    )
    parser.add_argument(
        "--simulator-workers",
        type=int,
        default=_recommended_workers(),
        help="Number of simulator workers to configure.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    showdown_dir = Path(args.showdown_dir).resolve()
    config_path = showdown_dir / "config" / "config.js"
    workers = max(int(args.simulator_workers), 1)

    _upsert_fast_block(config_path, workers)
    print(f"Updated: {config_path}")
    print(f"Configured simulator workers: {workers}")
    print("Restart your Showdown server for changes to take effect.")


if __name__ == "__main__":
    main()


