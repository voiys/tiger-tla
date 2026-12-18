#!/usr/bin/env python3
"""Tiger-TLA multi-front anti-regression gate (3 rings, zero external deps).

Rings:
  - canary : 12 in-repo bench/holdout specs + 20x ColdStartMicro batch (+ 11 diverse
             tlaplus/Examples Arena specs when --examples-dir / cache is present).
  - arena  : All 158 official tlaplus/Examples Arena models (exact manifest.json rules).
  - wild   : Pinned external permissive-license real-world specs (bench/wild_holdout.json).
  - gpu    : Metal GPU verification (fails loud on silent CPU fallback; splits compile/exec ms).
  - scale  : Multicore scaling check (1/4/8 workers + distinct-state invariance).

Zero-jitter structural locks (`--structural-only`, safe on noisy GitHub Actions):
  - Hard-asserts ReleaseSafe (`perf.build_mode in ("safe", "ReleaseSafe")`).
  - Locks verdict, exact distinct count, tier/subtier (promotions allowed, demotions fail),
    IR action/pred/view compilation coverage, eval_fallbacks, vm_interp_steps, and peak_table_bytes.

Same-host interleaved ABABAB timing & OS peak RSS (`--base` + `--bin`):
  - Measures exact CPU time (`ru_utime + ru_stime`), wall time, and OS peak RSS (`ru_maxrss`)
    via `os.wait4`.
  - Auto-confirms any >1.12x wall/CPU regression with R=5 interleaved ABABAB trials.

Exit codes:
  0 = green
  1 = hard regression / parity failure / build_mode violation
  2 = warning only (soft threshold crossed)
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_DIR = REPO_ROOT / "bench" / "holdout"
HOLDOUT_MANIFEST = HOLDOUT_DIR / "holdout.json"
WILD_MANIFEST = REPO_ROOT / "bench" / "wild_holdout.json"
BASELINES_DIR = REPO_ROOT / "bench" / "baselines"

EXAMPLES_URL = "https://github.com/tlaplus/Examples.git"
EXAMPLES_PINNED_SHA = "59fd4c8af32d7e4d6787a5547a8955a0e0aa893e"

# Exact Arena manifest rules (mirroring soasme/tlaplus-arena src/arena/examples.py).
ARENA_EXPECTED = {
    "success": "ok",
    "safety failure": "violation",
    "liveness failure": "violation",
}
ARENA_SKIP = {
    "specifications/ewd998/EWD998ChanTrace.cfg",
}

# 11 diverse Arena canary models spanning every engine tier & hotspot.
ARENA_CANARY_IDS = (
    "CheckpointCoordination/MCCheckpointCoordination",
    "SlushProtocol/SlushMedium",
    "ewd998/EWD998PCal",
    "KeyValueStore/MCKVsnap",
    "Huang/Huang",
    "cf1s-folklore/cf1s_folklore",
    "Bakery-Boulangerie/MCBoulanger",
    "transaction_commit/TwoPhase",
    "lamport_mutex/MCLamportMutex",
    "transaction_commit/PaxosCommit",
    "LeastCircularSubstring/MCLeastCircularSubstringMedium",
)

# Explicit subtier performance hierarchy (higher is faster; promotion is always allowed).
SUBTIER_RANK: dict[str, int] = {
    "unknown": 0,
    "general_ast": 20,
    "general_unpacked_vm": 40,
    "general_packed_vm": 50,
    "general_packed_jit": 60,
    "bitpack_sharded": 70,
    "bitpack_atomic": 75,
    "bitpack_paged": 78,
    "bitpack_direct": 80,
    "jit_host_rt": 85,
    "jit_pure": 90,
    "gpu_sim": 92,
    "gpu_metal_hash": 95,
    "gpu_metal_dense": 100,
    "symbolic": 80,
    "simulate": 50,
}

VIOLATION_STATUSES = frozenset(
    {"invariant", "deadlock", "property", "action_property", "assumption", "assertion"}
)
SAFE_BUILD_MODES = frozenset({"safe", "ReleaseSafe"})


def default_cache_dir() -> Path:
    env = os.environ.get("TTLA_GATE_CACHE")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "tiger-tla-gate"


def measure_process(
    cmd: list[str], cwd: Path, timeout_s: float
) -> tuple[int | None, bool, float, float, float, str]:
    """Run command with os.wait4 to capture exact wall ms, CPU ms, and OS peak RSS MB."""
    with tempfile.TemporaryFile() as out_f:
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=out_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        timed_out = False
        done = threading.Event()

        def watchdog() -> None:
            nonlocal timed_out
            if not done.wait(timeout_s):
                timed_out = True
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)

        th = threading.Thread(target=watchdog, daemon=True)
        th.start()
        _, wait_status, usage = os.wait4(proc.pid, 0)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        done.set()
        th.join()
        out_f.seek(0)
        output = out_f.read().decode("utf-8", errors="replace")

    cpu_ms = (usage.ru_utime + usage.ru_stime) * 1000.0
    rss_div = float(1 << 20) if platform.system() == "Darwin" else float(1 << 10)
    rss_mb = usage.ru_maxrss / rss_div
    rc = None if timed_out else os.waitstatus_to_exitcode(wait_status)
    return rc, timed_out, wall_ms, cpu_ms, rss_mb, output


def parse_perf_json(output: str) -> dict[str, Any] | None:
    for line in reversed(output.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and "status" in obj:
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def run_case_once(
    bin_path: Path,
    spec: Path,
    cfg: Path | None,
    *,
    workers: int = 1,
    timeout_s: float = 120.0,
    extra_args: list[str] | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    cmd = [str(bin_path), "--perf-json", "-workers", str(workers)]
    if extra_args:
        cmd.extend(extra_args)
    if cfg is not None:
        cmd.extend(["-config", str(cfg)])
    cmd.append(str(spec))
    run_cwd = cwd or spec.parent
    rc, timed_out, wall_ms, cpu_ms, rss_mb, out = measure_process(cmd, run_cwd, timeout_s)
    parsed = parse_perf_json(out)
    perf = (parsed or {}).get("perf") or {}
    return {
        "rc": rc,
        "timed_out": timed_out,
        "status": "timeout" if timed_out else (parsed or {}).get("status", "crash"),
        "distinct": (parsed or {}).get("distinct"),
        "generated": (parsed or {}).get("generated"),
        "depth": (parsed or {}).get("depth"),
        "wall_ms": round(wall_ms, 3),
        "cpu_ms": round(cpu_ms, 3),
        "rss_mb": round(rss_mb, 2),
        "perf": perf,
        "tail": "" if parsed is not None else "\n".join(out.splitlines()[-12:]),
    }


def measure_cold_start(bin_path: Path, rounds: int = 20) -> dict[str, Any]:
    spec = HOLDOUT_DIR / "ColdStartMicro.tla"
    cfg = HOLDOUT_DIR / "ColdStartMicro.cfg"
    # Warm filesystem cache once before timing.
    first = run_case_once(bin_path, spec, cfg, workers=1, timeout_s=15.0)
    walls: list[float] = []
    cpus: list[float] = []
    for _ in range(rounds):
        r = run_case_once(bin_path, spec, cfg, workers=1, timeout_s=15.0)
        if r["status"] != "ok" or r["distinct"] != 4:
            raise RuntimeError(f"ColdStartMicro failed: {r}")
        walls.append(r["wall_ms"])
        cpus.append(r["cpu_ms"])
    return {
        "rounds": rounds,
        "median_wall_ms": round(statistics.median(walls), 3),
        "median_cpu_ms": round(statistics.median(cpus), 3),
        "p90_wall_ms": round(sorted(walls)[int(len(walls) * 0.9)], 3),
        "build_mode": first["perf"].get("build_mode", "unknown"),
        "target": first["perf"].get("target", "unknown"),
    }


def ensure_git_checkout(url: str, sha: str, dest: Path, allow_fetch: bool) -> Path:
    if dest.exists():
        try:
            cur = subprocess.check_output(
                ["git", "-C", str(dest), "rev-parse", "HEAD"], text=True
            ).strip()
            if cur == sha:
                return dest
        except subprocess.CalledProcessError:
            pass
    if not allow_fetch:
        raise RuntimeError(
            f"Missing pinned repo checkout at {dest} ({url}@{sha[:12]}); "
            "pass --allow-fetch or --examples-dir."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        subprocess.run(["git", "init", "-q", str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "remote", "add", "origin", url], check=True)
    subprocess.run(
        ["git", "-C", str(dest), "fetch", "--depth", "1", "origin", sha],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    subprocess.run(
        ["git", "-C", str(dest), "checkout", "-q", "--detach", sha],
        check=True,
    )
    return dest


def load_arena_models(examples_dir: Path, max_runtime: str = "00:01:00") -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for manifest in sorted(examples_dir.glob("specifications/*/manifest.json")):
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for module in data.get("modules", []):
            for model in module.get("models", []):
                if (
                    model.get("mode") == "exhaustive search"
                    and model.get("result") in ARENA_EXPECTED
                    and model.get("runtime") != "unknown"
                    and model.get("runtime", "99:99:99") <= max_runtime
                    and "action composition" not in module.get("features", [])
                    and model.get("path") not in ARENA_SKIP
                ):
                    mid = (
                        model["path"]
                        .removeprefix("specifications/")
                        .removesuffix(".cfg")
                    )
                    found.append(
                        {
                            "name": f"arena/{mid}",
                            "arena_id": mid,
                            "spec": examples_dir / module["path"],
                            "cfg": examples_dir / model["path"],
                            "expect_kind": ARENA_EXPECTED[model["result"]],
                            "expect_distinct": model.get("distinctStates"),
                            "ring": "arena",
                        }
                    )
    return found


def load_holdout_cases() -> list[dict[str, Any]]:
    data = json.loads(HOLDOUT_MANIFEST.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for c in data["cases"]:
        out.append(
            {
                "name": f"holdout/{c['name']}",
                "spec": HOLDOUT_DIR / c["spec"],
                "cfg": HOLDOUT_DIR / c["config"] if c.get("config") else None,
                "expect_exact": c["expect"],
                "expect_distinct": c.get("min_distinct"),
                "ring": "holdout",
            }
        )
    return out


def load_wild_cases(cache_dir: Path, allow_fetch: bool) -> list[dict[str, Any]]:
    data = json.loads(WILD_MANIFEST.read_text(encoding="utf-8"))
    repos = data["repos"]
    repo_paths: dict[str, Path] = {}
    for rname, rinfo in repos.items():
        dest = cache_dir / "wild" / rname
        repo_paths[rname] = ensure_git_checkout(rinfo["url"], rinfo["sha"], dest, allow_fetch)
    out: list[dict[str, Any]] = []
    for c in data["cases"]:
        root = repo_paths[c["repo"]]
        out.append(
            {
                "name": f"wild/{c['name']}",
                "spec": root / c["spec"],
                "cfg": root / c["config"] if c.get("config") else None,
                "ring": "wild",
                "category": c.get("category", "wild"),
            }
        )
    return out


def verdict_matches(case: dict[str, Any], res: dict[str, Any]) -> tuple[bool, str]:
    st = res["status"]
    if res.get("timed_out"):
        return False, "timeout"
    if "expect_exact" in case and case["expect_exact"] is not None:
        if st != case["expect_exact"]:
            return False, f"status {st!r} != expected {case['expect_exact']!r}"
    if "expect_kind" in case and case["expect_kind"] is not None:
        ek = case["expect_kind"]
        if ek == "ok" and st != "ok":
            return False, f"status {st!r} != ok"
        if ek == "violation" and st not in VIOLATION_STATUSES:
            return False, f"status {st!r} not a violation"
    exp_d = case.get("expect_distinct")
    if exp_d is not None and res["distinct"] != exp_d:
        return False, f"distinct {res['distinct']} != expected {exp_d}"
    return True, ""


def compare_structural(
    name: str,
    base: dict[str, Any],
    cand: dict[str, Any],
    *,
    workers: int,
    allow_non_safe: bool,
) -> tuple[list[str], list[str], list[str]]:
    """Compare zero-jitter structural & memory counters. Returns (fails, warns, wins)."""
    fails: list[str] = []
    warns: list[str] = []
    wins: list[str] = []

    bp = base.get("perf") or {}
    cp = cand.get("perf") or {}

    if not allow_non_safe and cp.get("build_mode") not in SAFE_BUILD_MODES:
        fails.append(f"{name}: build_mode={cp.get('build_mode')!r} (must be ReleaseSafe/safe)")

    if base.get("status") != cand.get("status"):
        fails.append(f"{name}: status {base.get('status')} -> {cand.get('status')}")
    if base.get("distinct") is not None and base.get("distinct") != cand.get("distinct"):
        fails.append(f"{name}: distinct {base.get('distinct')} -> {cand.get('distinct')}")

    b_sub = bp.get("subtier", "unknown")
    c_sub = cp.get("subtier", "unknown")
    b_rank = SUBTIER_RANK.get(b_sub, 0)
    c_rank = SUBTIER_RANK.get(c_sub, 0)
    if c_rank < b_rank:
        fails.append(f"{name}: subtier demotion {b_sub}({b_rank}) -> {c_sub}({c_rank})")
    elif c_rank > b_rank:
        wins.append(f"{name}: subtier promoted {b_sub} -> {c_sub}")

    same_general = bp.get("tier") == "general" and cp.get("tier") == "general"
    if same_general:
        for fld in ("ir_actions_compiled", "ir_preds_compiled"):
            bv = int(bp.get(fld, 0))
            cv = int(cp.get(fld, 0))
            if cv < bv:
                fails.append(f"{name}: {fld} dropped {bv} -> {cv}")
            elif cv > bv:
                wins.append(f"{name}: {fld} rose {bv} -> {cv}")
        if bp.get("ir_view_compiled") and not cp.get("ir_view_compiled"):
            fails.append(f"{name}: ir_view_compiled True -> False")

        b_fb = int(bp.get("eval_fallbacks", 0))
        c_fb = int(cp.get("eval_fallbacks", 0))
        if (b_fb == 0 and c_fb > 0) or (b_fb > 0 and c_fb > max(int(b_fb * 1.01), b_fb + 2)):
            fails.append(f"{name}: eval_fallbacks spiked {b_fb} -> {c_fb}")

        if workers == 1 and b_sub == c_sub:
            b_st = int(bp.get("vm_interp_steps", 0))
            c_st = int(cp.get("vm_interp_steps", 0))
            b_cpu_s = float(base.get("cpu_ms", 0.0))
            c_cpu_s = float(cand.get("cpu_ms", 0.0))
            clearly_faster = b_cpu_s > 0 and c_cpu_s > 0 and c_cpu_s <= b_cpu_s * 0.90
            if b_st > 0 and c_st > max(int(b_st * 1.15), b_st + 1000):
                msg = f"{name}: vm_interp_steps +{((c_st/b_st)-1)*100:.1f}% ({b_st}->{c_st})"
                (warns if clearly_faster else fails).append(msg)
            elif b_st > 0 and c_st > max(int(b_st * 1.05), b_st + 500):
                warns.append(f"{name}: vm_interp_steps +{((c_st/b_st)-1)*100:.1f}% ({b_st}->{c_st})")

    b_tbl = int(bp.get("peak_table_bytes", 0))
    c_tbl = int(cp.get("peak_table_bytes", 0))
    if b_tbl > 0 and c_tbl > 1_048_576:
        ratio = c_tbl / b_tbl
        if b_sub == c_sub:
            if ratio > 1.10:
                fails.append(
                    f"{name}: peak_table_bytes {ratio:.2f}x ({b_tbl/1e6:.2f}MB -> {c_tbl/1e6:.2f}MB)"
                )
            elif ratio > 1.05:
                warns.append(
                    f"{name}: peak_table_bytes {ratio:.2f}x ({b_tbl/1e6:.2f}MB -> {c_tbl/1e6:.2f}MB)"
                )
        elif c_tbl > 64_000_000 and ratio > 1.50:
            fails.append(
                f"{name}: peak_table_bytes {ratio:.2f}x ({b_tbl/1e6:.2f}MB -> {c_tbl/1e6:.2f}MB)"
            )
    elif b_tbl > 1_048_576 and c_tbl < b_tbl * 0.85:
        wins.append(f"{name}: peak_table_bytes {b_tbl/1e6:.2f}MB -> {c_tbl/1e6:.2f}MB")

    if bp.get("tier") == "gpu":
        if cp.get("tier") != "gpu":
            fails.append(f"{name}: GPU fell back to {cp.get('tier')}/{c_sub}")
        else:
            b_ex = int(bp.get("metal_exec_ms", 0))
            c_ex = int(cp.get("metal_exec_ms", 0))
            if b_ex > 0 and c_ex > max(int(b_ex * 1.15), b_ex + 5):
                fails.append(f"{name}: metal_exec_ms {b_ex}ms -> {c_ex}ms")
            b_cm = int(bp.get("metal_compile_ms", 0))
            c_cm = int(cp.get("metal_compile_ms", 0))
            if b_cm > 0 and c_cm > max(int(b_cm * 1.25), b_cm + 20):
                fails.append(f"{name}: metal_compile_ms {b_cm}ms -> {c_cm}ms")

    return fails, warns, wins


def interleaved_ab(
    base_bin: Path,
    cand_bin: Path,
    case: dict[str, Any],
    *,
    rounds: int,
    workers: int,
    timeout_s: float,
    extra_args: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run interleaved ABABAB trials so thermal/turbo drift affects both equally."""
    base_runs: list[dict[str, Any]] = []
    cand_runs: list[dict[str, Any]] = []
    for r in range(rounds):
        order = ("base", "cand") if (r % 2 == 0) else ("cand", "base")
        for who in order:
            b = base_bin if who == "base" else cand_bin
            res = run_case_once(
                b,
                case["spec"],
                case["cfg"],
                workers=workers,
                timeout_s=timeout_s,
                extra_args=extra_args,
            )
            (base_runs if who == "base" else cand_runs).append(res)

    def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
        rep = dict(runs[-1])
        rep["wall_ms"] = round(statistics.median(x["wall_ms"] for x in runs), 3)
        rep["cpu_ms"] = round(statistics.median(x["cpu_ms"] for x in runs), 3)
        rep["rss_mb"] = round(statistics.median(x["rss_mb"] for x in runs), 2)
        rep["trials"] = len(runs)
        return rep

    return summarize(base_runs), summarize(cand_runs)


def check_wasm_budget(
    wasm_path: Path, base_bytes: int | None
) -> tuple[dict[str, Any], list[str]]:
    fails: list[str] = []
    if not wasm_path.exists():
        return {"present": False}, [f"wasm: missing {wasm_path}"]
    size = wasm_path.stat().st_size
    imports_count: int | None = None
    if shutil.which("node"):
        code = (
            "const fs=require('fs');"
            "const m=new WebAssembly.Module(fs.readFileSync(process.argv[1]));"
            "console.log(WebAssembly.Module.imports(m).length);"
        )
        p = subprocess.run(["node", "-e", code, str(wasm_path)], capture_output=True, text=True)
        if p.returncode != 0:
            fails.append(f"wasm: node validation failed: {p.stderr.strip()}")
        else:
            imports_count = int(p.stdout.strip())
            if imports_count != 0:
                fails.append(f"wasm: host imports={imports_count} (expected 0)")
    if base_bytes is not None and size > max(int(base_bytes * 1.03), base_bytes + 15_360):
        fails.append(f"wasm: size grew {base_bytes} -> {size} bytes (+{size - base_bytes} B)")
    return {"present": True, "bytes": size, "imports": imports_count}, fails


def probe_binary_meta(bin_path: Path) -> tuple[str, str]:
    r = run_case_once(
        bin_path,
        HOLDOUT_DIR / "ColdStartMicro.tla",
        HOLDOUT_DIR / "ColdStartMicro.cfg",
        workers=1,
        timeout_s=15.0,
    )
    perf = r.get("perf") or {}
    return perf.get("target", "unknown"), perf.get("build_mode", "unknown")


def run_scale_tier(bin_path: Path, workers_list: list[int], timeout_s: float) -> int:
    cases = [
        ("holdout/LeaseRaftCas", HOLDOUT_DIR / "LeaseRaftCas.tla", HOLDOUT_DIR / "LeaseRaftCas.cfg"),
        ("holdout/BranchingPlusCal", HOLDOUT_DIR / "BranchingPlusCal.tla", HOLDOUT_DIR / "BranchingPlusCal.cfg"),
        ("holdout/TokenBucketRateLimit", HOLDOUT_DIR / "TokenBucketRateLimit.tla", HOLDOUT_DIR / "TokenBucketRateLimit.cfg"),
    ]
    fails: list[str] = []
    print(f"=== Scale tier ({bin_path}, workers={workers_list}) ===")
    for name, spec, cfg in cases:
        seen_distinct: set[int] = set()
        parts: list[str] = []
        for w in workers_list:
            r = run_case_once(bin_path, spec, cfg, workers=w, timeout_s=timeout_s)
            if r["status"] != "ok":
                fails.append(f"{name} w={w}: status={r['status']}")
            if r["distinct"] is not None:
                seen_distinct.add(r["distinct"])
            parts.append(f"{w}w={r['wall_ms']:.1f}ms/{r['rss_mb']:.1f}MB")
        if len(seen_distinct) != 1:
            fails.append(f"{name}: distinct varied across workers: {seen_distinct}")
        print(f"  {name:30s} " + "  ".join(parts))
    if fails:
        for f in fails:
            print(f"FAIL: {f}")
        return 1
    print("PASS: scale tier green.")
    return 0


def diff_baselines(base_path: Path, cand_path: Path) -> int:
    """Print a concise markdown before/after scorecard between two perf_gate JSON reports."""
    bdoc = json.loads(base_path.read_text(encoding="utf-8"))
    cdoc = json.loads(cand_path.read_text(encoding="utf-8"))
    bcases = bdoc.get("cases", {})
    ccases = cdoc.get("cases", {})
    shared = sorted(set(bcases) & set(ccases))
    b_cpu = sum(float(bcases[k]["cpu_ms"]) for k in shared) / 1000.0
    c_cpu = sum(float(ccases[k]["cpu_ms"]) for k in shared) / 1000.0
    b_max_rss = max((float(bcases[k]["rss_mb"]) for k in shared), default=0.0)
    c_max_rss = max((float(ccases[k]["rss_mb"]) for k in shared), default=0.0)
    b_med_rss = statistics.median([float(bcases[k]["rss_mb"]) for k in shared]) if shared else 0.0
    c_med_rss = statistics.median([float(ccases[k]["rss_mb"]) for k in shared]) if shared else 0.0
    ratios = [
        float(ccases[k]["cpu_ms"]) / float(bcases[k]["cpu_ms"])
        for k in shared
        if max(float(bcases[k]["cpu_ms"]), float(ccases[k]["cpu_ms"])) >= 25.0
        and float(bcases[k]["cpu_ms"]) > 0.0
    ]
    geomean = math.exp(sum(math.log(max(r, 1e-6)) for r in ratios) / len(ratios)) if ratios else 1.0
    print(f"### Perf Gate Diff: `{base_path.name}` -> `{cand_path.name}` ({len(shared)} shared)")
    print(
        f"- **Total CPU:** `{b_cpu:.2f}s` -> `{c_cpu:.2f}s` "
        f"(`{b_cpu / max(c_cpu, 1e-6):.2f}x`)"
    )
    print(f"- **Geomean (`>=25ms`, n={len(ratios)}):** `{geomean:.3f}x`")
    print(
        f"- **RSS (med / max):** `{b_med_rss:.1f} / {b_max_rss:.1f} MB` -> "
        f"`{c_med_rss:.1f} / {c_max_rss:.1f} MB`"
    )
    speedups = sorted(
        (
            (k, float(bcases[k]["cpu_ms"]), float(ccases[k]["cpu_ms"]))
            for k in shared
            if float(bcases[k]["cpu_ms"]) >= 25.0
        ),
        key=lambda t: t[2] - t[1],
    )
    print("\nTop CPU wins:")
    for k, bms, cms in speedups[:10]:
        if cms < bms:
            print(f"  - `{k}`: `{bms:.1f}ms` -> `{cms:.1f}ms` (`{bms / max(cms, 0.1):.2f}x`)")
    ram_wins = sorted(
        (
            (k, float(bcases[k]["rss_mb"]), float(ccases[k]["rss_mb"]))
            for k in shared
            if float(bcases[k]["rss_mb"]) - float(ccases[k]["rss_mb"]) >= 5.0
        ),
        key=lambda t: t[2] - t[1],
    )
    if ram_wins:
        print("\nTop RAM wins:")
        for k, br, cr in ram_wins[:10]:
            print(f"  - `{k}`: `{br:.1f}MB` -> `{cr:.1f}MB` (`-{br - cr:.1f}MB`)")
    return 0


def measure_perf_stat(cmd: list[str], cwd: Path, timeout_s: float) -> dict[str, Any] | None:
    """Optional Linux 1-pass perf stat (<=4 :u events = zero multiplexing)."""
    if platform.system() != "Linux" or not shutil.which("perf"):
        return None
    pcmd = [
        "perf",
        "stat",
        "-x,",
        "-e",
        "instructions:u,cycles:u,LLC-load-misses:u,branch-misses:u",
        "--",
        *cmd,
    ]
    try:
        p = subprocess.run(
            pcmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout_s
        )
    except Exception:
        return None
    out: dict[str, Any] = {}
    for line in p.stderr.splitlines():
        parts = line.split(",")
        if len(parts) < 3:
            continue
        val_s, ev = parts[0].strip(), parts[2].strip()
        if not val_s.isdigit():
            continue
        if ev.startswith("instructions"):
            out["instructions"] = int(val_s)
        elif ev.startswith("cycles"):
            out["cycles"] = int(val_s)
        elif ev.startswith("LLC-load-misses"):
            out["llc_misses"] = int(val_s)
        elif ev.startswith("branch-misses"):
            out["branch_misses"] = int(val_s)
    if "instructions" in out and out.get("cycles", 0) > 0:
        out["ipc"] = round(out["instructions"] / out["cycles"], 3)
    return out or None


def main() -> int:
    ap = argparse.ArgumentParser(description="Tiger-TLA multi-front anti-regression gate")
    ap.add_argument(
        "--tier",
        choices=("canary", "arena", "wild", "gpu", "scale"),
        default="canary",
    )
    ap.add_argument("--bin", type=Path, default=REPO_ROOT / "zig-out" / "bin" / "ttla")
    ap.add_argument("--base", type=Path, default=None, help="Baseline ttla binary for ABABAB duel")
    ap.add_argument("--baseline", type=Path, default=None, help="JSON baseline lockfile path")
    ap.add_argument("--examples-dir", type=Path, default=None, help="Local tlaplus/Examples checkout")
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    ap.add_argument("--allow-fetch", action="store_true", help="Shallow-clone pinned repos if absent")
    ap.add_argument("--holdout-only", action="store_true", help="Canary: only in-repo bench/holdout/")
    ap.add_argument("--structural-only", action="store_true", help="CI mode: 0%%-jitter locks only")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--confirm-rounds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-runtime", default="00:01:00")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--allow-non-safe", action="store_true")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--wasm", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--max-rss-mb", type=float, default=None, help="Hard peak RSS ceiling (MB)")
    ap.add_argument("--perf-stat", action="store_true", help="Linux: attach 4-event :u perf stat")
    ap.add_argument(
        "--diff-baseline",
        nargs=2,
        metavar=("BASE_JSON", "CAND_JSON"),
        type=Path,
        default=None,
        help="Print markdown scorecard comparing two perf_gate JSON reports",
    )
    args = ap.parse_args()

    if args.diff_baseline is not None:
        return diff_baselines(args.diff_baseline[0], args.diff_baseline[1])

    cand_bin = args.bin.resolve()
    if not cand_bin.exists():
        print(f"FAIL: candidate binary not found: {cand_bin}", file=sys.stderr)
        return 1
    base_bin = args.base.resolve() if args.base else None
    if base_bin and not base_bin.exists():
        print(f"FAIL: baseline binary not found: {base_bin}", file=sys.stderr)
        return 1

    target, build_mode = probe_binary_meta(cand_bin)
    if not args.allow_non_safe and build_mode not in SAFE_BUILD_MODES:
        print(
            f"FAIL: candidate {cand_bin} built with mode={build_mode!r}; "
            "ReleaseSafe (`safe`) required (use --allow-non-safe only for experiments).",
            file=sys.stderr,
        )
        return 1

    if args.tier == "scale":
        return run_scale_tier(cand_bin, [1, 4, 8], args.timeout)

    baseline_path = args.baseline
    if baseline_path is None:
        suffix = "canary-holdout" if (args.tier == "canary" and args.holdout_only) else args.tier
        baseline_path = BASELINES_DIR / f"{suffix}-{target}.json"

    baseline_doc: dict[str, Any] | None = None
    if baseline_path.exists() and not args.update_baseline:
        baseline_doc = json.loads(baseline_path.read_text(encoding="utf-8"))

    # Assemble cases for selected ring.
    cases: list[dict[str, Any]] = []
    extra_args: list[str] = []
    if args.tier == "canary":
        cases.extend(load_holdout_cases())
        if not args.holdout_only:
            ex_dir = args.examples_dir
            if ex_dir is None:
                cand_ex = args.cache_dir / "Examples"
                if cand_ex.exists() or args.allow_fetch:
                    ex_dir = ensure_git_checkout(
                        EXAMPLES_URL, EXAMPLES_PINNED_SHA, cand_ex, args.allow_fetch
                    )
            if ex_dir is not None and ex_dir.exists():
                by_id = {m["arena_id"]: m for m in load_arena_models(ex_dir, args.max_runtime)}
                missing = [aid for aid in ARENA_CANARY_IDS if aid not in by_id]
                if missing:
                    print(f"FAIL: missing ARENA_CANARY_IDS in {ex_dir}: {missing}", file=sys.stderr)
                    return 1
                for aid in ARENA_CANARY_IDS:
                    cases.append(by_id[aid])
    elif args.tier == "arena":
        ex_dir = args.examples_dir
        if ex_dir is None:
            ex_dir = ensure_git_checkout(
                EXAMPLES_URL, EXAMPLES_PINNED_SHA, args.cache_dir / "Examples", args.allow_fetch
            )
        cases = load_arena_models(ex_dir, args.max_runtime)
    elif args.tier == "wild":
        cases = load_wild_cases(args.cache_dir, args.allow_fetch)
    elif args.tier == "gpu":
        extra_args = ["--gpu"]
        cases = [
            {
                "name": "gpu/TokenBucketRateLimit",
                "spec": HOLDOUT_DIR / "TokenBucketRateLimit.tla",
                "cfg": HOLDOUT_DIR / "TokenBucketRateLimit.cfg",
                "expect_exact": "ok",
                "expect_distinct": 13464,
                "ring": "gpu",
            },
            {
                "name": "gpu/ColdStartMicro",
                "spec": HOLDOUT_DIR / "ColdStartMicro.tla",
                "cfg": HOLDOUT_DIR / "ColdStartMicro.cfg",
                "expect_exact": "ok",
                "expect_distinct": 4,
                "ring": "gpu",
            },
        ]

    if not cases:
        print("FAIL: no cases assembled for selected tier.", file=sys.stderr)
        return 1

    rounds = args.rounds
    if rounds is None:
        rounds = 1 if (args.structural_only or args.tier in ("arena", "wild") or base_bin is None) else 3

    print(
        f"=== ttla perf_gate tier={args.tier} cases={len(cases)} target={target} "
        f"mode={build_mode} workers={args.workers} structural_only={args.structural_only} ===",
        flush=True,
    )

    hard_fails: list[str] = []
    warns: list[str] = []
    wins: list[str] = []
    results_map: dict[str, dict[str, Any]] = {}
    base_live_map: dict[str, dict[str, Any]] = {}
    geomean_ratios: list[float] = []

    for idx, c in enumerate(cases, 1):
        name = c["name"]
        if base_bin is not None:
            b_res, c_res = interleaved_ab(
                base_bin,
                cand_bin,
                c,
                rounds=rounds,
                workers=args.workers,
                timeout_s=args.timeout,
                extra_args=extra_args,
            )
            base_live_map[name] = b_res
        else:
            c_res = run_case_once(
                cand_bin,
                c["spec"],
                c["cfg"],
                workers=args.workers,
                timeout_s=args.timeout,
                extra_args=extra_args,
            )
            b_res = (baseline_doc or {}).get("cases", {}).get(name)

        results_map[name] = c_res
        if args.perf_stat and not c_res.get("timed_out"):
            cmd = [str(cand_bin), "--perf-json", "-workers", str(args.workers), *extra_args]
            if c["cfg"] is not None:
                cmd.extend(["-config", str(c["cfg"])])
            cmd.append(str(c["spec"]))
            pmu = measure_perf_stat(cmd, c["spec"].parent, args.timeout)
            if pmu:
                if c_res.get("distinct") and "instructions" in pmu:
                    pmu["ins_per_distinct"] = round(pmu["instructions"] / c_res["distinct"], 1)
                c_res["pmu"] = pmu
        if args.max_rss_mb is not None and float(c_res.get("rss_mb", 0.0)) > args.max_rss_mb:
            hard_fails.append(
                f"{name}: rss_mb {c_res['rss_mb']:.1f}MB > hard RSS ceiling {args.max_rss_mb:.1f}MB"
            )
        ok_v, why_v = verdict_matches(c, c_res)
        if not ok_v:
            hard_fails.append(f"{name}: parity failure ({why_v})")
        if args.tier == "gpu" and (c_res.get("perf") or {}).get("tier") != "gpu":
            hard_fails.append(
                f"{name}: expected gpu tier, got {(c_res.get('perf') or {}).get('tier')}/"
                f"{(c_res.get('perf') or {}).get('subtier')}"
            )

        if b_res is not None:
            s_fails, s_warns, s_wins = compare_structural(
                name,
                b_res,
                c_res,
                workers=args.workers,
                allow_non_safe=args.allow_non_safe,
            )
            hard_fails.extend(s_fails)
            warns.extend(s_warns)
            wins.extend(s_wins)

            if not args.structural_only:
                b_ms = float(b_res.get("cpu_ms", 0.0))
                c_ms = float(c_res.get("cpu_ms", 0.0))
                if max(b_ms, c_ms) >= 25.0 and b_ms > 0.0:
                    ratio = c_ms / b_ms
                    # Auto-confirm flagged timing regression with R=5 ABABAB when --base is given.
                    if ratio > 1.12 and base_bin is not None and rounds < args.confirm_rounds:
                        b2, c2 = interleaved_ab(
                            base_bin,
                            cand_bin,
                            c,
                            rounds=args.confirm_rounds,
                            workers=args.workers,
                            timeout_s=args.timeout,
                            extra_args=extra_args,
                        )
                        b_ms, c_ms = float(b2["cpu_ms"]), float(c2["cpu_ms"])
                        ratio = c_ms / b_ms if b_ms > 0 else 1.0
                        c_res["confirmed_cpu_ms"] = c_ms
                        c_res["confirmed_base_cpu_ms"] = b_ms
                    geomean_ratios.append(ratio)
                    if ratio > 1.20:
                        hard_fails.append(
                            f"{name}: cpu_ms regressed {ratio:.2f}x ({b_ms:.1f}ms -> {c_ms:.1f}ms)"
                        )
                    elif ratio > 1.10:
                        warns.append(
                            f"{name}: cpu_ms slower {ratio:.2f}x ({b_ms:.1f}ms -> {c_ms:.1f}ms)"
                        )
                    elif ratio < 0.90:
                        wins.append(
                            f"{name}: cpu_ms faster {ratio:.2f}x ({b_ms:.1f}ms -> {c_ms:.1f}ms)"
                        )

                b_rss = float(b_res.get("rss_mb", 0.0))
                c_rss = float(c_res.get("rss_mb", 0.0))
                if b_rss > 0 and c_rss > max(b_rss * 1.20, b_rss + 16.0):
                    hard_fails.append(f"{name}: rss_mb spiked {b_rss:.1f}MB -> {c_rss:.1f}MB")

        pf = c_res.get("perf") or {}
        if args.tier != "arena" or (idx % 20 == 0) or idx == len(cases) or not ok_v:
            print(
                f"  [{idx:3d}/{len(cases)}] {name:46s} {c_res['status']:13s} "
                f"dist={str(c_res['distinct']):>8s} cpu={c_res['cpu_ms']:7.1f}ms "
                f"rss={c_res['rss_mb']:5.1f}MB {pf.get('subtier', '?')}",
                flush=True,
            )

    # Suite geomean check.
    geomean = (
        math.exp(sum(math.log(max(r, 1e-6)) for r in geomean_ratios) / len(geomean_ratios))
        if geomean_ratios
        else 1.0
    )
    if not args.structural_only and geomean_ratios:
        if geomean > 1.06:
            hard_fails.append(f"suite geomean regressed {geomean:.3f}x across {len(geomean_ratios)} models")
        elif geomean > 1.03:
            warns.append(f"suite geomean slower {geomean:.3f}x across {len(geomean_ratios)} models")

    # Cold-start micro-batch on canary tier.
    cold_res: dict[str, Any] | None = None
    if args.tier == "canary" and not args.structural_only:
        cold_res = measure_cold_start(cand_bin, rounds=20)
        b_cold = (
            measure_cold_start(base_bin, rounds=20)
            if base_bin is not None
            else (baseline_doc or {}).get("cold_start")
        )
        if b_cold:
            bc = float(b_cold["median_wall_ms"])
            cc = float(cold_res["median_wall_ms"])
            if cc > max(bc * 1.25, bc + 1.5):
                hard_fails.append(f"cold_start median {bc:.2f}ms -> {cc:.2f}ms")
        print(
            f"  [cold] ColdStartMicro x20 median={cold_res['median_wall_ms']:.2f}ms "
            f"p90={cold_res['p90_wall_ms']:.2f}ms",
            flush=True,
        )

    # Optional WASM byte + 0-import budget.
    wasm_res: dict[str, Any] | None = None
    if args.wasm is not None:
        base_wasm_bytes = ((baseline_doc or {}).get("wasm") or {}).get("bytes")
        wasm_res, w_fails = check_wasm_budget(args.wasm, base_wasm_bytes)
        hard_fails.extend(w_fails)
        print(f"  [wasm] {wasm_res}", flush=True)

    # Summary totals.
    total_cpu_s = round(sum(r["cpu_ms"] for r in results_map.values()) / 1000.0, 3)
    total_wall_s = round(sum(r["wall_ms"] for r in results_map.values()) / 1000.0, 3)
    median_rss_mb = round(statistics.median(r["rss_mb"] for r in results_map.values()), 2)
    max_rss_mb = round(max(r["rss_mb"] for r in results_map.values()), 2)

    git_sha = ""
    with contextlib.suppress(Exception):
        git_sha = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    report: dict[str, Any] = {
        "schema_version": 1,
        "tier": args.tier,
        "holdout_only": bool(args.holdout_only),
        "target": target,
        "build_mode": build_mode,
        "workers": args.workers,
        "git_sha": git_sha,
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": {
            "cases": len(results_map),
            "total_cpu_s": total_cpu_s,
            "total_wall_s": total_wall_s,
            "median_rss_mb": median_rss_mb,
            "max_rss_mb": max_rss_mb,
            "geomean_vs_base": round(geomean, 4),
            "hard_fails": len(hard_fails),
            "warns": len(warns),
            "wins": len(wins),
        },
        "cold_start": cold_res,
        "wasm": wasm_res,
        "cases": results_map,
    }

    if args.update_baseline:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote baseline: {baseline_path}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"Summary: cases={len(results_map)} cpu={total_cpu_s:.2f}s wall={total_wall_s:.2f}s "
        f"med_rss={median_rss_mb:.1f}MB max_rss={max_rss_mb:.1f}MB geomean={geomean:.3f}x"
    )
    if wins:
        print(f"Improvements ({len(wins)}):")
        for w in wins[:15]:
            print(f"  + {w}")
    if warns:
        print(f"Warnings ({len(warns)}):")
        for w in warns[:20]:
            print(f"  ! {w}")
    if hard_fails:
        print(f"HARD FAILS ({len(hard_fails)}):")
        for f in hard_fails[:40]:
            print(f"  X {f}")
        return 1
    if warns:
        return 2
    print("GATE GREEN.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
