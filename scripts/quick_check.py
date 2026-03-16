"""Run lightweight local quality checks for AlphaMon."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _run(command: list[str], cwd: Path) -> int:
    print(f"[check] running: {' '.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=cwd, check=False)
    print(f"[check] return code: {completed.returncode}", flush=True)
    return int(completed.returncode)


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    python_exe = sys.executable

    steps = [
        [python_exe, "-m", "compileall", "alphamon"],
        [python_exe, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-q"],
    ]

    for command in steps:
        code = _run(command, project_root)
        if code != 0:
            return code

    print("[check] all checks passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
