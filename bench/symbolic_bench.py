#!/usr/bin/env python3
"""Bucket 4A / 4B / 2B benchmark harness for tiger-tla (`ttla`).

Kept strictly separate from Buckets 1-3: results go to bench/symbolic_history.jsonl and
bench/SYMBOLIC_PROGRESSION.md only, never to bench/history.jsonl or bench/PROGRESSION.md.

Buckets
  4A  Symbolic / IC3 / SMT: unbounded inductive safety proofs (`--symbolic` k-induction,
      `--prove`) and deep-bound safety bugs (`--symbolic --symbolic-depth N`,
      `--symbolic=ic3 --ic3-solver PATH`, `--export-btor2`). Optional external tools
      (rIC3, bitwuzla, pono, apalache-mc) are auto-detected on PATH and reported as
      "not installed" when absent.
  4B  Certified explicit reductions: unreduced `ttla` (the oracle) vs `ttla --por` (Mode B)
      and `ttla --auto-symmetry` on passing AND buggy specs: wall time, distinct states,
      reduction ratio and strict verdict parity.
  2B  Incremental cache: cold populate (`ttla --cache`), warm unchanged re-check, and warm
      invariant-only edits that (a) still pass (rc=0) and (b) newly violate (rc=12), which
      proves `--cache` re-checks the edited invariant instead of returning a stale `ok`.

Mandatory verdict parity gate: a safe spec must come back safe/proved and a buggy spec must
come back violated (with the expected exit code). Anything else (wrong verdict, bounded-only
"inconclusive" on a safe spec, error, timeout) is listed under Did Not Qualify with the exact
reason. The script exits 2 if any `ttla` row fails the gate (results are still written).

Usage
  python3 bench/symbolic_bench.py --bin ./zig-out/bin/ttla --tag "<tag>" --rounds 3
  python3 bench/symbolic_bench.py --rebuild-views
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "bench"
EXAMPLES = REPO_ROOT / "examples"
SYMBOLIC_HISTORY_JSONL = BENCH_DIR / "symbolic_history.jsonl"
SYMBOLIC_PROGRESSION_MD = BENCH_DIR / "SYMBOLIC_PROGRESSION.md"
COMMUNITY_MODULES = EXAMPLES / "community-modules"

EXTERNAL_TOOLS = ("rIC3", "bitwuzla", "pono", "apalache-mc")
IC3_SOLVERS = ("rIC3", "bitwuzla", "pono")

# ---------------------------------------------------------------------------------------
# Bucket 4A cases: expect is "safe" (must be proved for every depth) or "violated".
# ---------------------------------------------------------------------------------------
CASES_4A = [
    {
        "name": "SymSafe",
        "tla": "bench-symbolic/SymSafe.tla",
        "cfg": "bench-symbolic/SymSafe.cfg",
        "expect": "safe",
        "depth": 32,
        "inv": "Inv",
        "ind_inv": "IndInv",
        "what": "unbounded inductive proof (explicit BFS walks 200,001 states)",
    },
    {
        "name": "SymDeep",
        "tla": "bench-symbolic/SymDeep.tla",
        "cfg": "bench-symbolic/SymDeep.cfg",
        "expect": "violated",
        "depth": 48,
        "inv": "Inv",
        "ind_inv": None,
        "what": "safety bug at depth 40 (beyond the default --symbolic-depth 32)",
    },
]

# ---------------------------------------------------------------------------------------
# Bucket 4B cases: (name, tla, cfg, expected rc).
# ---------------------------------------------------------------------------------------
CASES_4B = [
    ("PorSafe", "bench-symbolic/PorProcs.tla", "bench-symbolic/PorSafe.cfg", 0),
    ("PorBug", "bench-symbolic/PorProcs.tla", "bench-symbolic/PorBug.cfg", 12),
    ("PorDeadlock", "bench-symbolic/PorProcs.tla", "bench-symbolic/PorDeadlock.cfg", 11),
    ("SymmSafe", "bench-symbolic/SymmProcs.tla", "bench-symbolic/SymmSafe.cfg", 0),
    ("SymmBug", "bench-symbolic/SymmProcs.tla", "bench-symbolic/SymmBug.cfg", 12),
    ("Commit", "fast-suite/Commit/Commit.tla", "fast-suite/Commit/Commit.cfg", 0),
    ("Queue", "fast-suite/Queue/Queue.tla", "fast-suite/Queue/Queue.cfg", 0),
    ("Store", "fast-suite/Store/Store.tla", "fast-suite/Store/Store.cfg", 12),
]
REDUCTION_MODES = {
    "oracle": [],
    "por": ["--por"],
    "auto-symmetry": ["--auto-symmetry"],
}

# ---------------------------------------------------------------------------------------
# Bucket 2B cases: invariant-only edits applied to the `Inv ==` line.
# ---------------------------------------------------------------------------------------
CASES_2B = [
    {
        "name": "CacheEdit",
        "tla": "bench-symbolic/CacheEdit.tla",
        "cfg": "bench-symbolic/CacheEdit.cfg",
        "inv_line": re.compile(r"^Inv == .*$", re.M),
        "edits": {
            "edit-pass": ("Inv == x <= N /\\ y <= N", 0),
            "edit-violate": ("Inv == x + y < 2 * N", 12),
        },
    },
]
CACHE_RIVALS_NOTE = "no rival checker with incremental state-space reuse is registered yet"

VERDICT_BY_RC = {0: "safe", 10: "assumption", 11: "deadlock", 12: "violated", 13: "property"}


# =======================================================================================
# Running
# =======================================================================================
def parse_json_line(text: str) -> dict:
    """Return the last JSON object printed on its own line, or {}."""
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return {}


def run_cmd(cmd: list[str], cwd: Path, timeout_s: int, env: dict | None = None) -> dict:
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout_s, env=env,
        )
    except subprocess.TimeoutExpired:
        return {"rc": None, "timed_out": True, "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "json": {}, "tail": f"timeout > {timeout_s}s"}
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out = (p.stdout or "") + "\n" + (p.stderr or "")
    tail = "\n".join([ln.strip() for ln in out.splitlines() if ln.strip()][-2:])[:240]
    return {"rc": p.returncode, "timed_out": False, "ms": ms, "json": parse_json_line(p.stdout or ""), "tail": tail}


def ttla_cmd(ttla: Path, tla: Path, cfg: Path, extra: list[str], workers: int) -> list[str]:
    cmd = [str(ttla), "-json", "-workers", str(workers)]
    if COMMUNITY_MODULES.exists():
        cmd.append(f"-DTLA-Library={COMMUNITY_MODULES}")
    return cmd + extra + ["-config", str(cfg), str(tla)]


def repeat(cmd_fn, rounds: int, cwd: Path, timeout_s: int) -> dict:
    """Run cmd_fn() `rounds` times; stop at the first run whose rc differs from the first."""
    runs, first = [], None
    for _ in range(rounds):
        r = run_cmd(cmd_fn(), cwd, timeout_s)
        if first is None:
            first = r
        runs.append(r)
        if r["timed_out"] or r["rc"] != first["rc"]:
            break
    last = runs[-1]
    flaky = any(r["rc"] != first["rc"] for r in runs)
    return {
        "rc": last["rc"],
        "timed_out": last["timed_out"],
        "json": last["json"],
        "tail": last["tail"],
        "runs_ms": [r["ms"] for r in runs],
        "ms": round(statistics.median(r["ms"] for r in runs), 2),
        "flaky": flaky,
    }


def detect_tools(path_env: str | None = None) -> dict:
    found = {}
    for tool in EXTERNAL_TOOLS:
        p = shutil.which(tool, path=path_env)
        found[tool] = p if p else "not installed"
    return found


# =======================================================================================
# Verdict classification (pure, unit-tested)
# =======================================================================================
def classify_ttla(engine: str, rc, j: dict, timed_out: bool = False) -> tuple[str, str]:
    """Map a ttla run to (verdict, detail). Verdicts: safe, bounded, violated, cti, deadlock,
    property, error, timeout."""
    if timed_out or rc is None:
        return "timeout", "timed out"
    msg = (j.get("message") or "")[:160]
    if engine == "prove":
        if j.get("proved") is True and rc == 0:
            return "safe", msg or "proved"
        if rc == 12:
            return "cti", f"not proved ({j.get('triage', '?')}): {msg}"
        return "error", f"rc={rc} {msg}"
    status = j.get("status")
    if rc == 0 and status in (None, "ok"):
        if engine.startswith("symbolic") or engine.startswith("ic3"):
            if j.get("symbolic_proved") is False:
                return "bounded", f"bounded-safe to k={j.get('symbolic_k')}; unbounded proof open"
            return "safe", msg or "proved"
        return "safe", msg or "no violation"
    if rc in VERDICT_BY_RC and rc != 0:
        return VERDICT_BY_RC[rc], msg or (status or "")
    return "error", f"rc={rc} {status or ''} {msg}".strip()


def classify_apalache(rcs: list) -> str:
    """Apalache exit codes (mod-infra/.../ExitCodes.scala): 0 = OK, 12 = counterexample."""
    if any(rc is None for rc in rcs):
        return "timeout"
    if any(rc == 12 for rc in rcs):
        return "violated"
    if all(rc == 0 for rc in rcs):
        return "safe"
    return "error"


def parity_4a(expect: str, verdict: str) -> tuple[bool, str]:
    """Mandatory verdict parity gate for Bucket 4A."""
    if expect == "safe":
        if verdict == "safe":
            return True, ""
        if verdict == "bounded":
            return False, "inconclusive: bounded-safe only, safe spec must be proved for all depths"
        return False, f"wrong verdict: {verdict} (expected safe/proved)"
    if verdict == "violated":
        return True, ""
    if verdict in ("safe", "bounded"):
        return False, f"missed bug: {verdict} (expected counterexample/violated)"
    return False, f"wrong verdict: {verdict} (expected counterexample/violated)"


def parity_rc(expected_rc: int, oracle_rc, rc) -> tuple[bool, str]:
    """Bucket 4B / 2B parity: rc must equal both the expectation and the unreduced oracle."""
    if rc is None:
        return False, "timeout"
    if rc != expected_rc:
        return False, f"rc={rc} != expected {expected_rc}"
    if oracle_rc is not None and rc != oracle_rc:
        return False, f"rc={rc} != oracle rc={oracle_rc}"
    return True, ""


# =======================================================================================
# Buckets
# =======================================================================================
def bench_4a(ttla: Path, rounds: int, workers: int, timeout_s: int, tools: dict, tmp: Path) -> list[dict]:
    rows = []
    for case in CASES_4A:
        tla, cfg = EXAMPLES / case["tla"], EXAMPLES / case["cfg"]
        engines: list[tuple[str, list[str]]] = [
            ("explicit", []),
            (f"symbolic (k<={case['depth']})", ["--symbolic", "--symbolic-depth", str(case["depth"])]),
        ]
        if case["expect"] == "safe":
            engines.append(("prove", ["--prove"]))
        for solver in IC3_SOLVERS:
            if tools.get(solver, "not installed") != "not installed":
                engines.append((f"ic3:{solver}", ["--symbolic=ic3", "--ic3-solver", tools[solver]]))
        for engine, extra in engines:
            r = repeat(lambda: ttla_cmd(ttla, tla, cfg, extra, workers), rounds, tla.parent, timeout_s)
            kind = "prove" if engine == "prove" else ("ic3" if engine.startswith("ic3") else
                                                       ("symbolic" if engine.startswith("symbolic") else "explicit"))
            verdict, detail = classify_ttla(kind, r["rc"], r["json"], r["timed_out"])
            ok, reason = parity_4a(case["expect"], verdict)
            if r["flaky"]:
                ok, reason = False, "non-deterministic rc across rounds"
            rows.append({
                "case": case["name"], "expect": case["expect"], "checker": "ttla", "engine": engine,
                "oracle": engine == "explicit", "verdict": verdict, "qualified": ok, "reason": reason,
                "rc": r["rc"], "ms": r["ms"], "runs_ms": r["runs_ms"], "detail": detail,
                "distinct": r["json"].get("distinct"), "symbolic_k": r["json"].get("symbolic_k"),
            })
            print(f"  4A {case['name']:8} {engine:20} {verdict:9} {'ok ' if ok else 'DNQ'} {r['ms']:>9.1f} ms {reason}", flush=True)
        for solver in IC3_SOLVERS:
            if tools.get(solver, "not installed") == "not installed":
                rows.append({"case": case["name"], "expect": case["expect"], "checker": "ttla",
                             "engine": f"ic3:{solver}", "oracle": False, "verdict": "not installed",
                             "qualified": None, "reason": "", "rc": None, "ms": None, "runs_ms": [],
                             "detail": f"{solver} not on PATH"})
        # BTOR2 export: informational (no verdict), records model size + export time.
        btor = tmp / f"{case['name']}.btor2"
        r = repeat(lambda: [str(ttla), "--export-btor2", str(btor), "-config", str(cfg), str(tla)],
                   rounds, tla.parent, timeout_s)
        rows.append({"case": case["name"], "expect": case["expect"], "checker": "ttla", "engine": "export-btor2",
                     "oracle": False, "verdict": "exported" if r["rc"] == 0 and btor.exists() else "error",
                     "qualified": None if r["rc"] == 0 else False,
                     "reason": "" if r["rc"] == 0 else f"export failed rc={r['rc']}",
                     "rc": r["rc"], "ms": r["ms"], "runs_ms": r["runs_ms"], "detail": btor2_stats(r["tail"])})
        rows.append(bench_apalache(case, tools, timeout_s))
    return rows


def btor2_stats(tail: str) -> str:
    """Keep only the model-size summary of `--export-btor2` output (drop temp paths)."""
    m = re.search(r"\((states=[^)]*)\)", tail)
    return m.group(1) if m else tail[:160]


def bench_apalache(case: dict, tools: dict, timeout_s: int) -> dict:
    row = {"case": case["name"], "expect": case["expect"], "checker": "apalache-mc", "oracle": False,
           "rc": None, "ms": None, "runs_ms": [], "reason": ""}
    exe = tools.get("apalache-mc", "not installed")
    if exe == "not installed":
        row.update({"engine": "apalache", "verdict": "not installed", "qualified": None, "detail": "apalache-mc not on PATH"})
        return row
    tla, cfg = EXAMPLES / case["tla"], EXAMPLES / case["cfg"]
    base = [exe, "check", f"--config={cfg}"]
    if case["expect"] == "safe" and case.get("ind_inv"):
        # Inductive-invariant recipe from apalache docs/src/apalache/running.md §1.5.
        ii = case["ind_inv"]
        steps = [
            base + ["--init=Init", f"--inv={ii}", "--length=0", str(tla)],
            base + [f"--init={ii}", f"--inv={ii}", "--length=1", str(tla)],
            base + [f"--init={ii}", f"--inv={case['inv']}", "--length=0", str(tla)],
        ]
        engine = "apalache (inductive)"
    else:
        steps = [base + [f"--inv={case['inv']}", f"--length={case['depth']}", str(tla)]]
        engine = f"apalache (bmc k<={case['depth']})"
    rcs, total = [], 0.0
    with tempfile.TemporaryDirectory(prefix="apalache_") as wd:
        for cmd in steps:
            r = run_cmd(cmd, Path(wd), timeout_s)
            rcs.append(r["rc"])
            total += r["ms"]
            if r["rc"] != 0:
                break
    verdict = classify_apalache(rcs)
    if verdict == "safe" and engine.startswith("apalache (bmc"):
        verdict = "bounded"
    ok, reason = parity_4a(case["expect"], verdict)
    row.update({"engine": engine, "verdict": verdict, "qualified": ok, "reason": reason, "rc": rcs[-1],
                "ms": round(total, 2), "runs_ms": [round(total, 2)], "detail": f"rcs={rcs}"})
    print(f"  4A {case['name']:8} {engine:20} {verdict:9} {'ok ' if ok else 'DNQ'} {total:>9.1f} ms {reason}", flush=True)
    return row


def bench_4b(ttla: Path, rounds: int, workers: int, timeout_s: int) -> list[dict]:
    rows = []
    for name, tla_rel, cfg_rel, exp_rc in CASES_4B:
        tla, cfg = EXAMPLES / tla_rel, EXAMPLES / cfg_rel
        oracle = None
        for mode, extra in REDUCTION_MODES.items():
            r = repeat(lambda: ttla_cmd(ttla, tla, cfg, extra, workers), rounds, tla.parent, timeout_s)
            j = r["json"]
            if mode == "oracle":
                oracle = r
            ok, reason = parity_rc(exp_rc, None if mode == "oracle" else oracle["rc"], r["rc"])
            if r["flaky"]:
                ok, reason = False, "non-deterministic rc across rounds"
            active_key = {"por": "por_active", "auto-symmetry": "auto_sym_active"}.get(mode)
            fallback_key = {"por": "por_fallback", "auto-symmetry": "auto_sym_fallback"}.get(mode)
            o_dist = oracle["json"].get("distinct") if oracle else None
            dist = j.get("distinct")
            rows.append({
                "case": name, "mode": mode, "expect_rc": exp_rc, "rc": r["rc"], "oracle_rc": oracle["rc"],
                "qualified": ok, "reason": reason, "ms": r["ms"], "runs_ms": r["runs_ms"],
                "oracle_ms": oracle["ms"], "distinct": dist, "oracle_distinct": o_dist,
                "reduction": round(o_dist / dist, 2) if (o_dist and dist) else None,
                "active": j.get(active_key) if active_key else None,
                "fallback": j.get(fallback_key) if fallback_key else None,
                "status": j.get("status"),
            })
            print(f"  4B {name:12} {mode:14} rc={r['rc']} {'ok ' if ok else 'DNQ'} {r['ms']:>8.1f} ms "
                  f"distinct={dist} {reason}", flush=True)
    return rows


def bench_2b(ttla: Path, rounds: int, workers: int, timeout_s: int) -> list[dict]:
    rows = []
    for case in CASES_2B:
        src_tla, src_cfg = EXAMPLES / case["tla"], EXAMPLES / case["cfg"]
        original = src_tla.read_text()
        if not case["inv_line"].search(original):
            raise RuntimeError(f"{src_tla}: no `Inv ==` line to edit")
        samples: dict[str, list[dict]] = {}

        def record(step: str, r: dict) -> None:
            samples.setdefault(step, []).append(r)

        for _ in range(rounds):
            with tempfile.TemporaryDirectory(prefix="ttla_cache_") as td:
                td_p = Path(td)
                tla, cfg = td_p / src_tla.name, td_p / src_cfg.name
                shutil.copy(src_cfg, cfg)
                tla.write_text(original)
                cache, snapshot = td_p / "cache", td_p / "cache-after-cold"
                cached = ["--cache", "--cache-dir", str(cache)]
                record("uncached", run_cmd(ttla_cmd(ttla, tla, cfg, [], workers), td_p, timeout_s))
                record("cold-populate", run_cmd(ttla_cmd(ttla, tla, cfg, cached, workers), td_p, timeout_s))
                if cache.exists():
                    shutil.copytree(cache, snapshot)
                record("warm-unchanged", run_cmd(ttla_cmd(ttla, tla, cfg, cached, workers), td_p, timeout_s))
                for step, (new_inv, _exp) in case["edits"].items():
                    # Each edit starts from the cache exactly as the cold pass left it.
                    if cache.exists():
                        shutil.rmtree(cache)
                    if snapshot.exists():
                        shutil.copytree(snapshot, cache)
                    tla.write_text(case["inv_line"].sub(new_inv.replace("\\", "\\\\"), original, count=1))
                    record(f"{step}-uncached", run_cmd(ttla_cmd(ttla, tla, cfg, [], workers), td_p, timeout_s))
                    record(step, run_cmd(ttla_cmd(ttla, tla, cfg, cached, workers), td_p, timeout_s))
                    tla.write_text(original)

        expected = {"uncached": 0, "cold-populate": 0, "warm-unchanged": 0}
        for step, (_inv, exp) in case["edits"].items():
            expected[step] = exp
            expected[f"{step}-uncached"] = exp
        order = ["uncached", "cold-populate", "warm-unchanged"]
        for step in case["edits"]:
            order += [f"{step}-uncached", step]
        for step in order:
            runs = samples[step]
            rcs = {r["rc"] for r in runs}
            rc = runs[-1]["rc"]
            oracle_step = "uncached" if step in ("cold-populate", "warm-unchanged") else (
                None if step.endswith("-uncached") or step == "uncached" else f"{step}-uncached")
            oracle_rc = samples[oracle_step][-1]["rc"] if oracle_step else None
            ok, reason = parity_rc(expected[step], oracle_rc, rc)
            if len(rcs) > 1:
                ok, reason = False, f"non-deterministic rc across rounds: {sorted(map(str, rcs))}"
            ms = round(statistics.median(r["ms"] for r in runs), 2)
            base_ms = (round(statistics.median(r["ms"] for r in samples[oracle_step]), 2)
                       if oracle_step else None)
            rows.append({
                "case": case["name"], "step": step, "expect_rc": expected[step], "rc": rc,
                "qualified": ok, "reason": reason, "ms": ms, "runs_ms": [r["ms"] for r in runs],
                "uncached_ms": base_ms,
                "speedup": round(base_ms / ms, 2) if (base_ms and ms) else None,
                "distinct": runs[-1]["json"].get("distinct"),
                "status": runs[-1]["json"].get("status"),
            })
            print(f"  2B {case['name']:10} {step:24} rc={rc} {'ok ' if ok else 'DNQ'} {ms:>8.1f} ms {reason}", flush=True)
    return rows


# =======================================================================================
# History + rendering
# =======================================================================================
def hardware(label: str | None) -> dict:
    cpu = "unknown"
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.startswith("model name"):
                cpu = ln.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor() or "unknown"
    vcpus = os.cpu_count() or 0
    ram_mb = None
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                ram_mb = int(ln.split()[1]) // 1024
    except OSError:
        pass
    return {
        "label": label or f"{vcpus}-vCPU {cpu}",
        "cpu_model": cpu, "vcpus": vcpus, "ram_mb": ram_mb,
        "uname": " ".join(platform.uname()[i] for i in (0, 2, 4)),
    }


def git_info() -> tuple[str, bool]:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "build.zig"], cwd=REPO_ROOT,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False


def load_history(path: Path = SYMBOLIC_HISTORY_JSONL) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def gate_counts(rows: list[dict]) -> tuple[int, int]:
    gated = [r for r in rows if r.get("qualified") is not None]
    return sum(1 for r in gated if r["qualified"]), len(gated)


def fmt_ms(v) -> str:
    return f"{v:.1f}" if isinstance(v, (int, float)) else "—"


def render(entries: list[dict]) -> str:
    lines = [
        "# tiger-tla Symbolic, Reductions & Incremental Cache Progression (Buckets 4A / 4B / 2B)",
        "",
        "Kept strictly separate from the immediate / warm CPU leaderboards in [`bench/PROGRESSION.md`](PROGRESSION.md) "
        "and the GPU log in [`bench/GPU_PROGRESSION.md`](GPU_PROGRESSION.md). Generated by `python3 bench/symbolic_bench.py`.",
        "",
        "**Mandatory Verdict Parity Gate:** safe specs must come back safe/proved, buggy specs must come back "
        "counterexample/violated with the expected exit code, and reduced or cached runs must match the unreduced, "
        "uncached `ttla` oracle. Anything else (wrong verdict, bounded-only result on a safe spec, error, timeout, "
        "non-deterministic exit code) is listed under **Did Not Qualify**. Timings are medians; check the hardware "
        "column before comparing runs.",
        "",
        "## Progression History",
        "",
        "| Run | Date | Tag | Hardware | `ttla` | 4A Parity | 4B Parity | 2B Parity | Notes |",
        "|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for i, e in enumerate(entries, 1):
        a = gate_counts(e.get("bucket4a", []))
        b = gate_counts(e.get("bucket4b", []))
        c = gate_counts(e.get("bucket2b", []))
        sha = f"`{e.get('git_sha', '?')}`" + ("*" if e.get("git_dirty") else "")
        lines.append(
            f"| {i} | {e['timestamp_utc'][:10]} | `{e['tag']}` | {e['hardware'].get('label', '?')} | "
            f"{e.get('ttla_version', '?')} ({sha}) | {a[0]}/{a[1]} | {b[0]}/{b[1]} | {c[0]}/{c[1]} | {e.get('notes', '')} |"
        )
    if not entries:
        return "\n".join(lines) + "\n"

    e = entries[-1]
    hw = e["hardware"]
    lines.extend([
        "",
        f"## Latest Run (`{e['tag']}` · {e['timestamp_utc']})",
        "",
        f"- **Hardware:** {hw.get('label')} · `{hw.get('cpu_model')}` · `{hw.get('vcpus')} vCPU` · "
        f"`{hw.get('ram_mb')} MiB RAM` · `{hw.get('uname')}`",
        f"- **Binary:** `{e.get('ttla_version', '?')}` · rounds={e.get('rounds')} · workers={e.get('workers')}",
        "- **External tools:** " + ", ".join(
            f"`{t}`: {'not installed' if p == 'not installed' else 'found'}" for t, p in e.get("tools", {}).items()
        ),
    ])

    rows = e.get("bucket4a", [])
    lines.extend([
        "",
        "### Bucket 4A · Symbolic / IC3 / SMT",
        "",
        "| Case | Expected | Checker | Engine | Verdict | Gate | Median (ms) | Detail |",
        "|---|---|---|---|---|---|---:|---|",
    ])
    for r in rows:
        gate = "oracle" if r.get("oracle") else ("—" if r["qualified"] is None else ("✅" if r["qualified"] else "❌ DNQ"))
        detail = (r.get("detail") or "").replace("|", "\\|").replace("\n", " ")[:120]
        lines.append(f"| `{r['case']}` | {r['expect']} | `{r['checker']}` | `{r['engine']}` | {r['verdict']} | "
                     f"{gate} | {fmt_ms(r.get('ms'))} | {detail} |")
    dnq = [r for r in rows if r.get("qualified") is False]
    if dnq:
        lines.extend(["", "**Did Not Qualify — Bucket 4A:**", "", "| Case | Checker | Engine | Failure Reason |",
                      "|---|---|---|---|"])
        for r in dnq:
            lines.append(f"| `{r['case']}` | `{r['checker']}` | `{r['engine']}` | {r['reason']} |")

    rows = e.get("bucket4b", [])
    lines.extend([
        "",
        "### Bucket 4B · Certified Explicit Reductions (`--por` Mode B, `--auto-symmetry`)",
        "",
        "Oracle = unreduced `ttla`. Reduction = oracle distinct states ÷ reduced distinct states "
        "(on buggy specs both runs stop at the first violation, so the ratio reflects the explored prefix).",
        "",
        "| Case | Expected rc | Mode | rc | Gate | Median (ms) | Oracle (ms) | Distinct | Reduction | Active / Fallback |",
        "|---|---:|---|---:|---|---:|---:|---:|---:|---|",
    ])
    for r in rows:
        gate = ("✅" if r["qualified"] else "❌ DNQ") if r["mode"] != "oracle" else ("oracle" if r["qualified"] else "❌ oracle")
        if r["mode"] == "oracle":
            act = "—"
        elif r.get("active"):
            act = "active"
        else:
            act = f"fallback: {r.get('fallback') or 'inactive'}"
        red = f"{r['reduction']:.2f}×" if r.get("reduction") else "—"
        lines.append(f"| `{r['case']}` | {r['expect_rc']} | `{r['mode']}` | {r['rc']} | {gate} | {fmt_ms(r['ms'])} | "
                     f"{fmt_ms(r['oracle_ms'])} | {r.get('distinct') if r.get('distinct') is not None else '—'} | {red} | {act} |")
    dnq = [r for r in rows if r.get("qualified") is False]
    if dnq:
        lines.extend(["", "**Did Not Qualify — Bucket 4B:**", "", "| Case | Mode | Failure Reason |", "|---|---|---|"])
        for r in dnq:
            lines.append(f"| `{r['case']}` | `{r['mode']}` | {r['reason']} |")

    rows = e.get("bucket2b", [])
    lines.extend([
        "",
        "### Bucket 2B · Incremental Cache (`ttla --cache`, invariant-only edits)",
        "",
        "Each edit starts from the cache exactly as the cold populate pass left it. `edit-violate` must return "
        f"`rc=12` (no stale `ok`). Rivals: {e.get('cache_rivals', CACHE_RIVALS_NOTE)}.",
        "",
        "| Case | Step | Expected rc | rc | Gate | Median (ms) | Uncached (ms) | Speedup | Distinct |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|",
    ])
    for r in rows:
        gate = "✅" if r["qualified"] else "❌ DNQ"
        sp = f"{r['speedup']:.2f}×" if r.get("speedup") else "—"
        lines.append(f"| `{r['case']}` | `{r['step']}` | {r['expect_rc']} | {r['rc']} | {gate} | {fmt_ms(r['ms'])} | "
                     f"{fmt_ms(r.get('uncached_ms'))} | {sp} | {r.get('distinct') if r.get('distinct') is not None else '—'} |")
    dnq = [r for r in rows if r.get("qualified") is False]
    if dnq:
        lines.extend(["", "**Did Not Qualify — Bucket 2B:**", "", "| Case | Step | Failure Reason |", "|---|---|---|"])
        for r in dnq:
            lines.append(f"| `{r['case']}` | `{r['step']}` | {r['reason']} |")

    lines.extend([
        "",
        "## Running",
        "",
        "```sh",
        'python3 bench/symbolic_bench.py --bin ./zig-out/bin/ttla --tag "<tag>" --rounds 3 --hardware-label "<host>"',
        "python3 bench/symbolic_bench.py --rebuild-views",
        "```",
        "",
    ])
    return "\n".join(lines)


def write_views(entries: list[dict], md_path: Path = SYMBOLIC_PROGRESSION_MD) -> None:
    md_path.write_text(render(entries))


def ttla_failures(entry: dict) -> list[str]:
    out = []
    for r in entry.get("bucket4a", []):
        if r.get("checker") == "ttla" and r.get("qualified") is False:
            out.append(f"4A {r['case']} {r['engine']}: {r['reason']}")
    for r in entry.get("bucket4b", []):
        if r.get("qualified") is False:
            out.append(f"4B {r['case']} {r['mode']}: {r['reason']}")
    for r in entry.get("bucket2b", []):
        if r.get("qualified") is False:
            out.append(f"2B {r['case']} {r['step']}: {r['reason']}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bucket 4A/4B/2B benchmark harness (symbolic, reductions, --cache)")
    ap.add_argument("--bin", default=str(REPO_ROOT / "zig-out" / "bin" / "ttla"), help="ttla binary")
    ap.add_argument("--tag", default="", help="short label for this run")
    ap.add_argument("--notes", default="", help="one-line description")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1, help="ttla -workers for every run (default 1)")
    ap.add_argument("--timeout", type=int, default=300, help="per-run timeout in seconds")
    ap.add_argument("--hardware-label", default=None, help='e.g. "8-vCPU Boat large" (default: auto)')
    ap.add_argument("--buckets", default="4a,4b,2b", help="comma list of buckets to run")
    ap.add_argument("--history", default=str(SYMBOLIC_HISTORY_JSONL))
    ap.add_argument("--markdown", default=str(SYMBOLIC_PROGRESSION_MD))
    ap.add_argument("--rebuild-views", action="store_true", help="re-render the markdown from the history")
    args = ap.parse_args(argv)

    history, md = Path(args.history), Path(args.markdown)
    if args.rebuild_views:
        entries = load_history(history)
        write_views(entries, md)
        print(f"Rebuilt {md} ({len(entries)} entries)")
        return 0
    if not args.tag:
        ap.error("--tag is required when running the benchmark")
    if args.rounds < 1:
        ap.error("--rounds must be >= 1")
    ttla = Path(args.bin).resolve()
    if not ttla.exists():
        ap.error(f"ttla binary not found: {ttla}")
    ver = subprocess.run([str(ttla), "--version"], capture_output=True, text=True)
    if ver.returncode != 0:
        print(f"error: `{ttla} --version` failed (rc={ver.returncode}): {ver.stderr.strip()}", file=sys.stderr)
        return 1
    version = ver.stdout.strip().splitlines()[0] if ver.stdout.strip() else "unknown"
    buckets = {b.strip().lower() for b in args.buckets.split(",") if b.strip()}
    tools = detect_tools()
    hw = hardware(args.hardware_label)
    print(f"ttla: {version} ({ttla})\nhardware: {hw}\ntools: {tools}", flush=True)

    with tempfile.TemporaryDirectory(prefix="symbolic_bench_") as td:
        tmp = Path(td)
        b4a = bench_4a(ttla, args.rounds, args.workers, args.timeout, tools, tmp) if "4a" in buckets else []
        b4b = bench_4b(ttla, args.rounds, args.workers, args.timeout) if "4b" in buckets else []
        b2b = bench_2b(ttla, args.rounds, args.workers, args.timeout) if "2b" in buckets else []

    sha, dirty = git_info()
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = {
        "run_id": f"{now}_{re.sub(r'[^a-zA-Z0-9._-]+', '-', args.tag)}",
        "timestamp_utc": now, "tag": args.tag, "notes": args.notes, "git_sha": sha, "git_dirty": dirty,
        "ttla_version": version, "rounds": args.rounds, "workers": args.workers, "hardware": hw,
        "tools": tools, "cache_rivals": CACHE_RIVALS_NOTE,
        "bucket4a": b4a, "bucket4b": b4b, "bucket2b": b2b,
    }
    entries = load_history(history)
    entries.append(entry)
    history.write_text("".join(json.dumps(x) + "\n" for x in entries))
    write_views(entries, md)
    print(f"\nLogged -> {history}\nRendered -> {md}", flush=True)
    for label, rows in (("4A", b4a), ("4B", b4b), ("2B", b2b)):
        ok, tot = gate_counts(rows)
        print(f"{label} parity: {ok}/{tot}", flush=True)
    fails = ttla_failures(entry)
    if fails:
        print("\nVERDICT PARITY GATE FAILED:\n  " + "\n  ".join(fails), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
