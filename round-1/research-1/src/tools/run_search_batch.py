#!/usr/bin/env python3
"""Run a batch of aii-web-tools searches, save raw output and a parsed JSONL record.

Usage: python3 tools/run_search_batch.py jobs.json [--workers 4]
jobs.json: [{"id": "L01", "mode": "general", "query": "..."}, ...]
"""
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = Path(os.environ["AII_WEB_TOOLS_DIR"])
PY = os.environ.get("PY") or sys.executable
SEARCH = str(SKILL_DIR / "scripts" / "aii_fast_web_search.py")
OUT_DIR = ROOT / "scratch" / "fetched" / "search"
RECORDS = ROOT / "scratch" / "search_records.jsonl"
DATE = "2026-12-24"


def parse(text):
    hits = []
    lines = text.splitlines()
    source = None
    m = re.search(r"\[(\w+) via ([^\]]+)\]", lines[0]) if lines else None
    if m:
        source = m.group(2)
    i = 1
    while i < len(lines):
        m = re.match(r"^(\d+)\. (.*)$", lines[i])
        if m:
            rank = int(m.group(1))
            title = m.group(2).strip()
            url = lines[i + 1].strip() if i + 1 < len(lines) else ""
            snip = ""
            if i + 2 < len(lines) and lines[i + 2].startswith("   "):
                snip = lines[i + 2].strip()
            hits.append({"rank": rank, "title": title, "url": url, "snippet": snip})
            i += 3
        else:
            i += 1
    return source, hits


def run_one(job):
    jid, mode, query = job["id"], job["mode"], job["query"]
    cmd = [PY, SEARCH, "--query", query, "--mode", mode, "--max-results", str(job.get("max_results", 10))]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        out = p.stdout
        err = p.stderr
        rc = p.returncode
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        err = "TIMEOUT"
        rc = -1
    out_dir = OUT_DIR / jid
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stdout.txt").write_text(out)
    (out_dir / "stderr.txt").write_text(err)
    source, hits = parse(out)
    rec = {
        "id": jid,
        "query": query,
        "mode": mode,
        "date": DATE,
        "source": source,
        "n_hits": len(hits),
        "rc": rc,
        "elapsed_s": round(time.time() - t0, 1),
        "hits": hits,
    }
    with open(RECORDS, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return jid, len(hits), source, rc


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            try:
                jid, n, src, rc = f.result()
                print(f"{jid}: {n} hits via {src} rc={rc}", flush=True)
            except Exception as e:
                print("ERR", e, flush=True)


if __name__ == "__main__":
    main()
