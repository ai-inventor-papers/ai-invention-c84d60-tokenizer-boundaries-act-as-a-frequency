#!/usr/bin/env python3
"""Grep a batch of URLs/PDFs with aii_fast_web_fetch.py grep, saving matches + JSONL record.

Usage: python3 tools/run_grep_batch.py jobs.json [workers]
jobs: [{"id": "...", "url": "...", "pattern": "...", "max_matches": 20,
        "context_chars": 300, "ignore_case": true}, ...]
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
OUT_DIR = ROOT / "scratch" / "fetched" / "grep"
RECORDS = ROOT / "scratch" / "grep_records.jsonl"


def run_one(job):
    jid, url, pattern = job["id"], job["url"], job["pattern"]
    out_path = OUT_DIR / f"{jid}.txt"
    cmd = [PY, FETCH, "grep", "--url", url, "--pattern", pattern,
           "--max-matches", str(job.get("max_matches", 20)),
           "--context-chars", str(job.get("context_chars", 300)),
           "--output", str(out_path)]
    if job.get("ignore_case", True):
        cmd += ["-i"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        out, err, rc = "", "TIMEOUT", -1
    txt = out_path.read_text() if out_path.exists() else ""
    rec = {
        "id": jid, "url": url, "pattern": pattern,
        "max_matches": job.get("max_matches", 20),
        "context_chars": job.get("context_chars", 300),
        "rc": rc, "chars_saved": len(txt),
        "head": (txt[:300] if txt else ""),
        "stderr": err[-300:],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(RECORDS, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return jid, rc, len(txt), rec["head"][:160]


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            try:
                jid, rc, n, head = f.result()
                print(f"{jid}: rc={rc} chars={n} | {head[:120]!r}", flush=True)
            except Exception as e:
                print("ERR", e, flush=True)


if __name__ == "__main__":
    main()
