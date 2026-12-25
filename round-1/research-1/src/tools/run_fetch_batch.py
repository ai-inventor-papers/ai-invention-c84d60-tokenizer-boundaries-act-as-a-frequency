#!/usr/bin/env python3
"""Fetch a batch of URLs with aii_fast_web_fetch.py and save text + a JSONL record.

Usage: python3 tools/run_fetch_batch.py jobs.json [workers]
jobs: [{"id": "...", "url": "...", "max_chars": 8000, "char_offset": 0}, ...]
"""
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PY") or sys.executable
FETCH = str(Path(os.environ["AII_WEB_TOOLS_DIR"]) / "scripts" / "aii_fast_web_fetch.py")
OUT_DIR = ROOT / "scratch" / "fetched" / "pages"
RECORDS = ROOT / "scratch" / "fetch_records.jsonl"


def run_one(job):
    jid, url = job["id"], job["url"]
    out_path = OUT_DIR / f"{jid}.txt"
    cmd = [PY, FETCH, "fetch", "--url", url, "--max-chars", str(job.get("max_chars", 8000))]
    if job.get("char_offset"):
        cmd += ["--char-offset", str(job["char_offset"])]
    cmd += ["--output", str(out_path)]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        out, err, rc = "", "TIMEOUT", -1
    txt = out_path.read_text() if out_path.exists() else ""
    rec = {
        "id": jid,
        "url": url,
        "max_chars": job.get("max_chars", 8000),
        "char_offset": job.get("char_offset", 0),
        "rc": rc,
        "chars_saved": len(txt),
        "status_line": (out.strip().splitlines() or [""])[-1][:200],
        "stderr": err[-300:],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(RECORDS, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return jid, rc, len(txt), rec["status_line"]


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            try:
                jid, rc, n, st = f.result()
                print(f"{jid}: rc={rc} chars={n} | {st[:100]}", flush=True)
            except Exception as e:
                print("ERR", e, flush=True)


if __name__ == "__main__":
    main()
