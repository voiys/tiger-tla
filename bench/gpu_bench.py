#!/usr/bin/env python3
"""Bucket 3: Standalone GPU Explicit-State BFS Benchmark Harness.

Strictly separated from CPU leaderboards (`bench/PROGRESSION.md`).
Partitions runs by GPU vendor/architecture (Apple Silicon Metal now; extensible
to NVIDIA CUDA and AMD ROCm/HIP) and enforces a mandatory CPU-oracle exact
distinct-state + verdict Qualification Gate on every model.

Outputs:
  - bench/gpu_history.jsonl   (append-only machine-readable log)
  - bench/GPU_PROGRESSION.md  (human-readable Bucket 3 progression & latest table)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "bench"
GPU_HISTORY = BENCH_DIR / "gpu_history.jsonl"
GPU_PROGRESSION = BENCH_DIR / "GPU_PROGRESSION.md"


def git_sha() -> str:
    p = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    return p.stdout.strip() or "unknown"


def detect_gpu_hardware() -> dict:
    sys_name = platform.system()
    gpu_name = "unknown"
    backend = "metal" if sys_name == "Darwin" else "unknown"
    if sys_name == "Darwin":
        p = subprocess.run(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if p.returncode == 0:
            try:
                data = json.loads(p.stdout)
                gpus = data.get("SPDisplaysDataType", [])
                if gpus:
                    g = gpus[0]
                    gpu_name = g.get("sppci_model") or g.get("_name") or "Apple Silicon"
                    cores = g.get("sppci_cores")
                    if cores:
                        gpu_name = f"{gpu_name} ({cores} GPU cores)"
            except Exception:
                pass
    return {
        "os": f"{sys_name} {platform.release()}",
        "arch": platform.machine(),
        "backend": backend,
        "gpu": gpu_name,
    }


def run_ttla(bin_path: Path, args: list[str], timeout: int = 180) -> tuple[float, dict]:
    t0 = time.perf_counter()
    p = subprocess.run([str(bin_path)] + args, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)
    ms = (time.perf_counter() - t0) * 1000.0
    out = p.stdout.strip()
    if out.startswith("{"):
        return ms, json.loads(out)
    return ms, {"status": f"rc={p.returncode}", "distinct": -1, "stderr": p.stderr[:300]}


def build_gpu_suite(td: Path) -> list[tuple[str, str, str]]:
    suite: list[tuple[str, str, str]] = [
        ("PaxosCommit (2RM)", "examples/tlaplus-examples/transaction_commit/PaxosCommit.tla", "examples/tlaplus-examples/transaction_commit/PaxosCommit.cfg"),
        ("MCLamportMutex", "examples/tlaplus-examples/lamport_mutex/MCLamportMutex.tla", "examples/tlaplus-examples/lamport_mutex/MCLamportMutex.cfg"),
    ]
    for k in (7, 8, 9, 10):
        parts = ", ".join(f"p{i}" for i in range(1, k + 1))
        cfg = td / f"Commit{k}.cfg"
        cfg.write_text(f"SPECIFICATION Spec\nCONSTANT Participants = {{{parts}}}\nINVARIANTS TypeOK Consistent\nCHECK_DEADLOCK FALSE\n")
        suite.append((f"Commit ({k}P)", "examples/fast-suite/Commit/Commit.tla", str(cfg)))
    for n in (5, 6, 7):
        cfg = td / f"Phil{n}.cfg"
        cfg.write_text(f"SPECIFICATION Spec\nCONSTANT Count = {n}\nINVARIANTS TypeOK NoSharedFork\nCHECK_DEADLOCK FALSE\n")
        suite.append((f"Philosophers N={n}", "examples/fast-suite/Philosophers/Philosophers.tla", str(cfg)))
    grid4_tla = td / "Grid4D16M.tla"
    grid4_cfg = td / "Grid4D16M.cfg"
    grid4_tla.write_text(
        "---- MODULE Grid4D16M ----\n"
        "EXTENDS Naturals\n"
        "VARIABLES a, b, c, d\n"
        "TypeOK == a \\in 0..63 /\\ b \\in 0..63 /\\ c \\in 0..63 /\\ d \\in 0..63\n"
        "Init == a = 0 /\\ b = 0 /\\ c = 0 /\\ d = 0\n"
        "Next ==\n"
        "  \\/ (a < 63 /\\ a' = a + 1 /\\ UNCHANGED <<b, c, d>>)\n"
        "  \\/ (b < 63 /\\ b' = b + 1 /\\ UNCHANGED <<a, c, d>>)\n"
        "  \\/ (c < 63 /\\ c' = c + 1 /\\ UNCHANGED <<a, b, d>>)\n"
        "  \\/ (d < 63 /\\ d' = d + 1 /\\ UNCHANGED <<a, b, c>>)\n"
        "====\n"
    )
    grid4_cfg.write_text("INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n")
    suite.append(("Grid4D (64^4)", str(grid4_tla), str(grid4_cfg)))
    return suite


def render_gpu_md(entries: list[dict]) -> None:
    lines = [
        "# tiger-tla Bucket 3 · GPU Explicit-State BFS Benchmark Log",
        "",
        "Strictly separated from CPU leaderboards ([`bench/PROGRESSION.md`](PROGRESSION.md)).",
        "Runs are partitioned by GPU hardware/backend (**3A Apple Silicon Metal**, future **3B NVIDIA CUDA** and **3C AMD ROCm/HIP**).",
        "",
        "**Correctness Qualification Gate:** Every GPU model run is cross-checked against CPU BFS (`ttla -workers auto`) on the same spec and config; any distinct-state or verdict mismatch disqualifies the run.",
        "",
    ]
    if not entries:
        GPU_PROGRESSION.write_text("\n".join(lines) + "\n")
        return

    lines.extend([
        "## Progression History (Bucket 3: GPU)",
        "",
        "| Run | Commit | Tag | Backend / Hardware | Qualified | Peak Throughput | `Commit (9P)` (10.1M) | `Philosophers N=7` (14.3M) | `Commit (10P)` (60.5M) | Notes |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for idx, e in enumerate(entries, 1):
        hw = e.get("hardware", {})
        models = {m["name"]: m for m in e.get("models", [])}
        qual = sum(1 for m in e.get("models", []) if m.get("qualified"))
        tot = len(e.get("models", []))
        peak_mps = max((m.get("gpu_mps", 0.0) for m in e.get("models", []) if m.get("qualified")), default=0.0)
        c9 = f"{models['Commit (9P)']['gpu_ms']:.1f} ms" if "Commit (9P)" in models else "—"
        p7 = f"{models['Philosophers N=7']['gpu_ms']:.1f} ms" if "Philosophers N=7" in models else "—"
        c10 = f"{models['Commit (10P)']['gpu_ms']:.1f} ms" if "Commit (10P)" in models else "—"
        lines.append(
            f"| {idx} ({e['timestamp_utc'][:10]}) | `{e['git_sha']}` | `{e['tag']}` | {hw.get('backend', '?')} · {hw.get('gpu', '?')} | {qual}/{tot} | **{peak_mps:.2f}M/s** | {c9} | {p7} | {c10} | {e.get('notes', '')} |"
        )

    latest = entries[-1]
    hw = latest.get("hardware", {})
    lines.extend([
        "",
        f"## Latest Bucket 3A Run (`{latest['tag']}` · {latest['timestamp_utc']})",
        "",
        f"- **Hardware:** `{hw.get('gpu', '?')}` · `{hw.get('backend', '?')}` · `{hw.get('os', '?')}` (`{hw.get('arch', '?')}`)",
        f"- **Rounds:** median of `{latest.get('rounds', 1)}` (cold MSL shader compile included in wall time)",
        "",
        "| Model | Distinct States | GPU Wall (ms) | GPU Throughput | Gate Parity |",
        "|---|---:|---:|---:|---|",
    ])
    disq = []
    for m in latest.get("models", []):
        if m.get("qualified"):
            lines.append(
                f"| `{m['name']}` | {m['distinct']:,} | **{m['gpu_ms']:.1f}** | {m['gpu_mps']:.2f}M states/s | EXACT |"
            )
        else:
            disq.append(m)
    if disq:
        lines.extend([
            "",
            "**Did Not Qualify (Failed CPU-Oracle Parity Gate):**",
            "",
            "| Model | Expected Distinct | GPU Distinct | Status |",
            "|---|---:|---:|---|",
        ])
        for m in disq:
            lines.append(f"| `{m['name']}` | {m.get('oracle_distinct', -1):,} | {m.get('distinct', -1):,} | {m.get('status', 'fail')} |")

    lines.extend([
        "",
        "## Running Bucket 3 GPU Benchmarks",
        "",
        "```sh",
        'python3 bench/gpu_bench.py --tag "<exp-name>" --rounds 3 --notes "<what changed>"',
        "```",
        "",
    ])
    GPU_PROGRESSION.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="zig-out/bin/ttla")
    ap.add_argument("--tag", default="gpu-run")
    ap.add_argument("--notes", default="")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--rebuild-views", action="store_true")
    args = ap.parse_args()

    entries: list[dict] = []
    if GPU_HISTORY.exists():
        entries = [json.loads(line) for line in GPU_HISTORY.read_text().splitlines() if line.strip()]

    if args.rebuild_views:
        render_gpu_md(entries)
        print(f"Rebuilt {GPU_PROGRESSION}")
        return

    bin_path = (REPO_ROOT / args.bin).resolve()
    hw = detect_gpu_hardware()
    results = []
    with tempfile.TemporaryDirectory(prefix="ttla_gpu_bench_") as td:
        suite = build_gpu_suite(Path(td))
        print(f"Bucket 3 GPU Benchmark ({hw['backend']} · {hw['gpu']}, rounds={args.rounds})")
        print(f"{'Model':<18} {'GPU med(ms)':>12} {'Distinct':>14} {'GPU M/s':>10} {'Gate':>8}")
        print("-" * 68)
        for name, tla, cfg in suite:
            _, oracle_j = run_ttla(bin_path, ["-workers", "auto", "-config", cfg, "-json", tla])
            oracle_d = oracle_j.get("distinct", -1)
            oracle_st = oracle_j.get("status")
            gpu_times = []
            last_j: dict = {}
            all_exact = True
            for _ in range(args.rounds):
                ms, jg = run_ttla(bin_path, ["--gpu", "-workers", "auto", "-config", cfg, "-json", tla])
                gpu_times.append(ms)
                last_j = jg
                if jg.get("distinct") != oracle_d or jg.get("status") != oracle_st or oracle_d <= 0:
                    all_exact = False
            med_ms = statistics.median(gpu_times)
            d = last_j.get("distinct", -1)
            mps = (d / (med_ms / 1000.0)) / 1e6 if (d > 0 and med_ms > 0) else 0.0
            gate = "EXACT" if all_exact else f"DISQ({d}/{oracle_d})"
            print(f"{name:<18} {med_ms:12.1f} {d:14,} {mps:9.2f}M {gate:>8}")
            results.append({
                "name": name,
                "distinct": d,
                "oracle_distinct": oracle_d,
                "status": last_j.get("status"),
                "gpu_ms": round(med_ms, 2),
                "gpu_samples_ms": [round(x, 2) for x in gpu_times],
                "gpu_mps": round(mps, 2),
                "qualified": all_exact,
            })

    entry = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha(),
        "tag": args.tag,
        "notes": args.notes,
        "rounds": args.rounds,
        "hardware": hw,
        "models": results,
    }
    entries.append(entry)
    GPU_HISTORY.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
    render_gpu_md(entries)
    print(f"Logged -> {GPU_HISTORY} and {GPU_PROGRESSION}")


if __name__ == "__main__":
    main()
