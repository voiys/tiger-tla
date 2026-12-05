#!/usr/bin/env python3
"""Run tiger-tla v0.4.0 across all runnable (.tla, .cfg) pairs in harvested_examples."""
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

WORK = Path("/home/user/bench_work")
HARVEST = WORK / "harvested_examples"
BIN = WORK / "bin" / "tiger-tla"
CM_DIR = HARVEST / "community-modules"
OUT_JSON = WORK / "harvest_tiger_check.json"

DISTINCT_RE = re.compile(r"([0-9][0-9,]*)\s+distinct states\s+found", re.IGNORECASE)
GENERATED_RE = re.compile(r"([0-9][0-9,]*)\s+states generated", re.IGNORECASE)


def check_one(entry: dict) -> dict:
    tla_rel = entry.get("tla")
    cfg_rel = entry.get("cfg")
    spec_id = entry["id"]
    if not cfg_rel:
        return {
            "id": spec_id,
            "source": entry["source"],
            "status": "skipped_no_cfg",
            "rc": None,
            "distinct": None,
            "generated": None,
            "ms": None,
            "error": None,
        }
    tla = HARVEST / tla_rel
    cfg = HARVEST / cfg_rel
    # Run with -workers 1 when running parallel jobs across 8 cores, or check sequentially with -workers auto?
    # Wait: plan says run `bin/tiger-tla -workers auto` (15s timeout per spec); sequential at 8 cores is super fast for small specs (~5-30ms each!)
    # Actually 1900 * 30ms = 57s total sequentially, avoiding multi-process contention! Let's use workers=2 outer parallelism or sequential with -workers auto!
    cmd = [str(BIN), "-workers", "auto", f"-DTLA-Library={CM_DIR}", "-config", str(cfg), str(tla)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, cwd=str(tla.parent), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        out = (p.stdout or "") + "\n" + (p.stderr or "")
        low = out.lower()
        panicked = any(m in low for m in ("panic:", "reached unreachable", "segmentation fault", "aborted (core dumped)"))
        dm = DISTINCT_RE.search(out)
        gm = GENERATED_RE.search(out)
        distinct = int(dm.group(1).replace(",", "")) if dm else None
        generated = int(gm.group(1).replace(",", "")) if gm else None
        if panicked:
            status = "panic"
        elif p.returncode == 0:
            status = "ok"
        elif p.returncode in (10, 11, 12, 13, 14):
            status = f"violation_{p.returncode}"
        else:
            status = f"error_{p.returncode}"
        err_line = None
        if status.startswith("error_") or status == "panic":
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            err_line = lines[-1][:240] if lines else None
        return {
            "id": spec_id,
            "source": entry["source"],
            "status": status,
            "rc": p.returncode,
            "distinct": distinct,
            "generated": generated,
            "ms": ms,
            "error": err_line,
        }
    except subprocess.TimeoutExpired:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "id": spec_id,
            "source": entry["source"],
            "status": "timeout",
            "rc": None,
            "distinct": None,
            "generated": None,
            "ms": ms,
            "error": "timeout > 8s",
        }


def main():
    manifest = json.loads((HARVEST / "MANIFEST.json").read_text())
    specs = manifest["specs"]
    results = []
    counts: dict[str, int] = {}
    for idx, entry in enumerate(specs, 1):
        res = check_one(entry)
        results.append(res)
        counts[res["status"]] = counts.get(res["status"], 0) + 1
        if idx % 200 == 0 or idx == len(specs):
            print(f"Progress: {idx}/{len(specs)} {counts}", flush=True)
    out = {
        "total_entries": len(specs),
        "status_counts": dict(sorted(counts.items())),
        "panics": [r for r in results if r["status"] == "panic"],
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print("Status summary:", counts)


if __name__ == "__main__":
    main()
