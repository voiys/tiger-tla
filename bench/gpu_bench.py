#!/usr/bin/env python3
"""Bucket 3: Standalone GPU Explicit-State BFS Benchmark Harness.

Strictly separated from CPU leaderboards (`bench/PROGRESSION.md`).
Partitions runs by GPU vendor/architecture (Apple Silicon Metal now; extensible
to NVIDIA CUDA and AMD ROCm/HIP) and enforces a mandatory CPU-oracle exact
distinct-state + verdict Qualification Gate on every model.

Every model is timed twice:
  - Cold: `TTLA_NO_GPU_CACHE=1` (no MTLBinaryArchive read or write; full pipeline build).
  - Warm: cached MTLBinaryArchive in an isolated, per-invocation `XDG_CACHE_HOME`
    (primed by one untimed run). Only compiled shader binaries are cached, never
    visited sets, counts, or verdicts.
Caveat: Apple's own per-application Metal shader cache cannot be disabled from user
space, so "Cold" means "no ttla archive", not "first compile ever on this machine".

Qualification Gate (EVERY timed run): distinct + verdict must equal the CPU oracle AND
the run must have stayed on the GPU (`TTLA_METAL_VERBOSE=1` reports the Metal context;
any `ttla-metal:` runtime-error / compile-failure line means a silent CPU fallback).

Outputs:
  - bench/gpu_history.jsonl   (append-only machine-readable log)
  - bench/GPU_PROGRESSION.md  (human-readable Bucket 3 progression & latest table)
  (`--dry-run` prints results without touching either file.)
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


FALLBACK_MARKERS = ("ttla-metal: GPU run ended in runtime error", "ttla-metal: MSL compile failed")


def run_ttla(bin_path: Path, args: list[str], timeout: int = 180, env: dict | None = None) -> tuple[float, dict]:
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            [str(bin_path)] + args, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout, env=env
        )
    except subprocess.TimeoutExpired:
        return (time.perf_counter() - t0) * 1000.0, {"status": "timeout", "distinct": -1, "stderr": ""}
    ms = (time.perf_counter() - t0) * 1000.0
    out = p.stdout.strip()
    if out.startswith("{"):
        j = json.loads(out)
        j["stderr"] = p.stderr
        return ms, j
    return ms, {"status": f"rc={p.returncode}", "distinct": -1, "stderr": p.stderr[:300]}


def gpu_engine_info(j: dict) -> tuple[bool, str]:
    """Returns (stayed_on_gpu, cache_status) from `TTLA_METAL_VERBOSE=1` stderr."""
    err = j.get("stderr", "")
    cache = "none"
    completed = False
    for line in err.splitlines():
        if line.startswith("ttla-metal: cache="):
            cache = line.split("=", 1)[1].strip()
        elif line.strip() == "ttla-metal: completed":
            completed = True
    on_gpu = completed and cache != "none" and not any(m in err for m in FALLBACK_MARKERS)
    return on_gpu, cache


def time_gpu_rounds(bin_path: Path, gpu_args: list[str], env: dict, rounds: int, oracle: tuple) -> dict:
    """Runs `rounds` timed GPU runs; every run must pass the exact-parity + on-GPU gate."""
    oracle_d, oracle_st = oracle
    times: list[float] = []
    caches: list[str] = []
    exact = oracle_d > 0
    on_gpu_all = True
    last: dict = {}
    for _ in range(rounds):
        ms, j = run_ttla(bin_path, gpu_args, env=env)
        on_gpu, cache = gpu_engine_info(j)
        times.append(ms)
        caches.append(cache)
        on_gpu_all = on_gpu_all and on_gpu
        if j.get("distinct") != oracle_d or j.get("status") != oracle_st:
            exact = False
        last = j
    return {
        "median_ms": statistics.median(times),
        "samples_ms": [round(x, 2) for x in times],
        "caches": caches,
        "exact": exact,
        "on_gpu": on_gpu_all,
        "last": last,
    }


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
        f"- **Rounds:** median of `{latest.get('rounds', 1)}` per column. **Cold** = `TTLA_NO_GPU_CACHE=1` (no MTLBinaryArchive; Apple's per-app OS shader cache may still be warm). **Warm** = cached MTLBinaryArchive (compiled shader binaries only; never states or verdicts).",
        "",
        "| Model | Distinct States | Cold Wall (ms) | Warm Wall (ms) | Cold Throughput | Gate Parity |",
        "|---|---:|---:|---:|---:|---|",
    ])
    disq = []
    for m in latest.get("models", []):
        if m.get("qualified"):
            warm = m.get("gpu_warm_ms")
            warm_s = f"**{warm:.1f}**" if warm is not None else "—"
            lines.append(
                f"| `{m['name']}` | {m['distinct']:,} | **{m['gpu_ms']:.1f}** | {warm_s} | {m['gpu_mps']:.2f}M states/s | EXACT |"
            )
        else:
            disq.append(m)
    if disq:
        lines.extend([
            "",
            "**Did Not Qualify (Failed CPU-Oracle Parity Gate):**",
            "",
            "| Model | Expected Distinct | GPU Distinct | Status | Reason |",
            "|---|---:|---:|---|---|",
        ])
        for m in disq:
            lines.append(
                f"| `{m['name']}` | {m.get('oracle_distinct', -1):,} | {m.get('distinct', -1):,} | {m.get('status', 'fail')} | {m.get('disq_reason', 'parity')} |"
            )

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
    ap.add_argument("--dry-run", action="store_true", help="print results; do not write history/progression")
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
        base_env = dict(os.environ)
        base_env["TTLA_METAL_VERBOSE"] = "1"
        base_env.pop("TTLA_GPU_VISITED", None)
        cold_env = dict(base_env, TTLA_NO_GPU_CACHE="1")
        warm_env = dict(base_env, XDG_CACHE_HOME=str(Path(td) / "xdg-cache"))
        warm_env.pop("TTLA_NO_GPU_CACHE", None)
        print(f"Bucket 3 GPU Benchmark ({hw['backend']} · {hw['gpu']}, rounds={args.rounds})")
        print(f"{'Model':<18} {'Cold(ms)':>10} {'Warm(ms)':>10} {'Distinct':>14} {'Cold M/s':>9} {'Gate':>12}")
        print("-" * 80)
        for name, tla, cfg in suite:
            _, oracle_j = run_ttla(bin_path, ["-workers", "auto", "-config", cfg, "-json", tla])
            oracle = (oracle_j.get("distinct", -1), oracle_j.get("status"))
            gpu_args = ["--gpu", "-workers", "auto", "-config", cfg, "-json", tla]
            cold = time_gpu_rounds(bin_path, gpu_args, cold_env, args.rounds, oracle)
            _, prime_j = run_ttla(bin_path, gpu_args, env=warm_env)  # untimed: writes the archive
            warm = time_gpu_rounds(bin_path, gpu_args, warm_env, args.rounds, oracle)
            prime_cache = gpu_engine_info(prime_j)[1]
            warm_hits = all(c == "hit" for c in warm["caches"])
            qualified = cold["exact"] and warm["exact"] and cold["on_gpu"] and warm["on_gpu"]
            reason = "" if qualified else (
                "CPU fallback (not on GPU)" if not (cold["on_gpu"] and warm["on_gpu"]) else "parity mismatch"
            )
            d = cold["last"].get("distinct", -1)
            cold_ms = cold["median_ms"]
            mps = (d / (cold_ms / 1000.0)) / 1e6 if (d > 0 and cold_ms > 0) else 0.0
            gate = "EXACT" if qualified else ("CPU-FALLBACK" if reason.startswith("CPU") else f"DISQ({d}/{oracle[0]})")
            print(f"{name:<18} {cold_ms:10.1f} {warm['median_ms']:10.1f} {d:14,} {mps:8.2f}M {gate:>12}"
                  f"  [prime={prime_cache} warm={'hit' if warm_hits else ','.join(warm['caches'])}]")
            results.append({
                "name": name,
                "distinct": d,
                "oracle_distinct": oracle[0],
                "status": cold["last"].get("status"),
                "gpu_ms": round(cold_ms, 2),
                "gpu_samples_ms": cold["samples_ms"],
                "gpu_warm_ms": round(warm["median_ms"], 2),
                "gpu_warm_samples_ms": warm["samples_ms"],
                "warm_cache": warm["caches"],
                "prime_cache": prime_cache,
                "gpu_mps": round(mps, 2),
                "qualified": qualified,
                "disq_reason": reason,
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
    if args.dry_run:
        print("--dry-run: not writing gpu_history.jsonl / GPU_PROGRESSION.md")
        print(json.dumps(entry, indent=2))
        return
    entries.append(entry)
    GPU_HISTORY.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
    render_gpu_md(entries)
    print(f"Logged -> {GPU_HISTORY} and {GPU_PROGRESSION}")


if __name__ == "__main__":
    main()
