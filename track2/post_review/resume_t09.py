"""Idempotent driver for the temperature-0.9 run.

Safe to run repeatedly (e.g. from a scheduled task):
  1. if 1500/1500 samples are logged, run temperature_compare.py and stop;
  2. if a generate.py run is already active, do nothing;
  3. otherwise start a detached generation run and return immediately.

Free-tier quota (1000 requests/day) means the 1500-call run spans ~2 calendar
days; each tick makes progress until the file is complete.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\M.Tech Thesis Phase I")
LOG = ROOT / "logs" / "post_review" / "gen_t0.9.jsonl"
GRADED = ROOT / "track2" / "post_review" / "graded_t0.9.json"
COMPARE = ROOT / "track2" / "post_review" / "temperature_compare.py"
TARGET = 1500


def ok_samples() -> int:
    if not LOG.exists():
        return 0
    count = 0
    with LOG.open("r", encoding="utf-8") as handle:
        for line in handle:
            if '"status": "ok"' in line:
                count += 1
    return count


def generate_is_running() -> bool:
    try:
        out = subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                "Where-Object { $_.CommandLine -match 'generate\\.py' } | "
                "Measure-Object | Select-Object -ExpandProperty Count",
            ],
            capture_output=True, text=True, timeout=60,
        )
        return int((out.stdout or "0").strip() or 0) > 0
    except Exception:
        return False


def main() -> int:
    done = ok_samples()
    print(f"[resume_t09] samples logged: {done}/{TARGET}")

    if done >= TARGET:
        if GRADED.exists() and GRADED.stat().st_mtime >= LOG.stat().st_mtime:
            print("[resume_t09] complete and graded; nothing to do")
            return 0
        print("[resume_t09] all samples present; grading")
        return subprocess.call([sys.executable, str(COMPARE)], cwd=ROOT)

    if generate_is_running():
        print("[resume_t09] a generate.py run is already active; leaving it alone")
        return 0

    stamp = __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S")
    out_log = ROOT / "logs" / "post_review" / f"resume_t09_{stamp}.out.log"
    err_log = out_log.with_suffix(".err.log")
    args = [
        "generation/generate.py",
        "--dataset", "track2/post_review/hard_questions_v2.json",
        "--n", "5",
        "--temperature", "0.9",
        "--provider", "groq",
        "--model", "qwen/qwen3.8-27b",
        "--reasoning-effort", "none",
        "--sleep", "22",
        "--log-path", "logs/post_review/gen_t0.9.jsonl",
    ]
    print(f"[resume_t09] starting generation -> {out_log}")
    subprocess.Popen(
        [sys.executable, *args], cwd=ROOT, stdin=subprocess.DEVNULL,
        stdout=out_log.open("w", encoding="utf-8"),
        stderr=err_log.open("w", encoding="utf-8"),
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
