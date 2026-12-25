#!/usr/bin/env python3
"""Entry point implementing the pre-registered experiment method and baselines.

Usage (from workspace root, using the project venv):
    python src/aiiexp/method.py                  # full protocol, B=2000, writes full_method_out.json
    python src/aiiexp/method.py smoke_run smoke 50 --no-audit
    python src/aiiexp/method.py --assemble-only  # reassemble output from saved artifacts + writer summary
    python src/aiiexp/method.py --execute-only   # run P0-P10 only (artifacts/results), no output write

Stages implemented here (and delegated to src/aiiexp modules): T0/T1/T2 unit checks,
P1 data, P2 tokenizers/matched cells, P3 layouts/coverage, P4 character Kneser-Ney,
P5/P6 base/marked scores + boundary baselines, P7 causal interventions/controls,
P8 paired bootstrap, P9 order-3/4/5 slice sensitivity, P10 verdict_table, P11 assembly.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Allow running from repo root or via `python -m`
HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from aiiexp.assembly import write_output  # type: ignore  # noqa: E402
from aiiexp.checks import run_unit_checks  # type: ignore  # noqa: E402
from aiiexp.pipeline import run_experiment  # type: ignore  # noqa: E402


def _summary_from_file(root: Path, explicit: str | None) -> str | None:
    if explicit:
        p = Path(explicit)
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            try:
                obj = json.loads(txt)
                if isinstance(obj, dict) and "summary" in obj:
                    return str(obj["summary"])
            except Exception:
                pass
            return txt
    for rel in ("results/summary_text.json", "results/summary.txt"):
        p = root / rel
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            try:
                obj = json.loads(txt)
                if isinstance(obj, dict) and "summary" in obj:
                    return str(obj["summary"])
            except Exception:
                pass
            return txt.strip()
    return None


def _run_audit(root: Path, B: int | None, no_audit: bool) -> dict | None:
    script = root / "results" / "headline_audit.py"
    if no_audit or not script.exists():
        return None
    cmd = [sys.executable, str(script), "--root", str(root)]
    if B is not None:
        cmd += ["--B", str(int(B))]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = {
        "script": "results/headline_audit.py",
        "returncode": proc.returncode,
        "elapsed_seconds": round(time.time() - t0, 3),
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-2000:],
    }
    (root / "results" / "headline_audit_run.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run tokenizer-boundary WikiText-2 experiment (CPU only)")
    ap.add_argument("root", nargs="?", default=".", help="run root directory (workspace or smoke_run)")
    ap.add_argument("target", nargs="?", default="full", choices=["full", "smoke"],
                    help="full protocol or smoke dry run")
    ap.add_argument("B", nargs="?", default=None, type=int, help="bootstrap repeats (full default 2000; smoke default 100)")
    ap.add_argument("--execute-only", action="store_true", help="run T0-P10 only; do not assemble full_method_out.json")
    ap.add_argument("--assemble-only", action="store_true", help="assemble full_method_out.json from saved artifacts")
    ap.add_argument("--no-audit", action="store_true", help="skip separate headline audit during default run")
    ap.add_argument("--summary-file", default=None, help="path to writer-provided summary prose file")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(parents=True, exist_ok=True)

    if args.assemble_only:
        summary = _summary_from_file(root, args.summary_file)
        info = write_output(root, summary_text=summary)
        print(json.dumps(info, indent=2))
        return 0

    t0 = time.time()
    unit = run_unit_checks(root)
    print(f"unit checks all_pass={unit.get('all_pass')} elapsed={unit.get('elapsed_seconds')}s", flush=True)
    smoke = args.target == "smoke"
    res = run_experiment(root, smoke=smoke, B=args.B)
    elapsed = round(time.time() - t0, 3)
    print(f"pipeline done target={args.target} B_used={res.get('B_used')} elapsed={elapsed}s", flush=True)
    facts = {
        "root_name": root.name, "target": args.target, "B_requested": args.B,
        "B_used": res.get("B_used"), "elapsed_seconds": elapsed,
        "unit_all_pass": unit.get("all_pass"),
        "primary_cell_id": (res.get("verdict") or {}).get("primary_cell_id"),
        "n_cells": len(res.get("cells") or []),
        "order_slice_B": 500,
        "artifacts_dir": "artifacts", "results_dir": "results", "checkpoints_dir": "checkpoints",
        "timing_memory_path": "artifacts/timing_memory.json",
        "verdict_path": "verdict_table.json",
    }
    (root / "results" / "run_facts.json").write_text(json.dumps(facts, indent=2, allow_nan=False))

    if args.execute_only:
        # print compact pointer only; no full_method_out.json written here
        print(json.dumps({"stage": "execute_only", "facts_path": "results/run_facts.json",
                          "root": root.name}, indent=2))
        return 0

    audit_run = _run_audit(root, res.get("B_used"), args.no_audit)
    summary = _summary_from_file(root, args.summary_file)
    info = write_output(root, summary_text=summary)
    if audit_run is not None:
        print(f"audit returncode={audit_run.get('returncode')} elapsed={audit_run.get('elapsed_seconds')}s", flush=True)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
