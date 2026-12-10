#!/usr/bin/env python3
"""Repeatable Boat 8-vCPU head-to-head benchmark & autoresearch progression logger.

Usage examples:
  # Seed the 2026-12-04 baseline into bench/history.{jsonl,tsv} and bench/PROGRESSION.md
  python3 bench/boat_autoresearch.py --seed-baseline

  # Run a full same-machine benchmark on a fresh Boat 8-vCPU VM (auto-deletes VM on exit)
  python3 bench/boat_autoresearch.py --tag "wave12-imm-exec" --profile full \\
      --notes "Phases 1-6: IR RECURSIVE, DirectSym orbit canon, shallow cmp, has_lazy_above cursor"

  # Fast inner-loop autoresearch run (tiger-tla + tla-next live anchor on Boat, ~1 min)
  python3 bench/boat_autoresearch.py --tag "exp-foo" --profile anchor --notes "try foo"

  # Regenerate bench/history.tsv and bench/PROGRESSION.md offline from bench/history.jsonl
  python3 bench/boat_autoresearch.py --rebuild-views

Correctness qualification gate (all buckets):
  * Distinct-state + verdict parity with Java TLC v1.8.0 on every model of a suite.
  * Bug gates in examples/: `Store` (safety, rc=12), `DeadlockGate` (deadlock, rc=11) and
    `LivenessGate` (temporal property, rc=13). A non-oracle checker that misses ANY gate is
    moved to "Did Not Qualify" with the exact failure reason.
  * Runs recorded before DeadlockGate/LivenessGate existed (Runs 1-16 in bench/history.jsonl)
    carry no keys for them and are rendered under the legacy Store-only Bucket 1A gate, so
    `--rebuild-views` never retroactively rewrites their leaderboards.

Bucket 2A tiger-tla-aot hook:
  When the built `ttla` advertises `--aot` in `--help`, the remote runner also benchmarks
  `tiger-tla-aot`: Cold (`--aot --no-aot-cache`) and Warm (`--aot` against a fresh per-model
  cache primed by one populate pass) on Suite 1 + bug gates and Suite 2, 8 workers. Every run
  is a fresh process (empty visited set). It renders next to `warpspec-warm` in Bucket 2A.

Buckets 4A/4B (symbolic / certified reductions) and 2B (`--cache`) live in
bench/symbolic_bench.py and bench/SYMBOLIC_PROGRESSION.md, never in this file's tables.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "bench"
RUNS_DIR = BENCH_DIR / "runs"
HISTORY_JSONL = BENCH_DIR / "history.jsonl"
HISTORY_TSV = BENCH_DIR / "history.tsv"
PROGRESSION_MD = BENCH_DIR / "PROGRESSION.md"
BASELINE_2026_12_04 = BENCH_DIR / "results_2026-12-04.json"
DEFAULT_RIVALS_CACHE = Path.home() / ".cache" / "tiger-tla-boat" / "rivals-x86_64-linux.tar.gz"
ZIG_LINUX_URL = "https://ziglang.org/download/0.16.0/zig-x86_64-linux-0.16.0.tar.xz"

EXHAUSTIVE_FAST_MODELS = ["Pipeline36", "Commit", "GameOfLife", "Philosophers", "Queue"]
SUITE2_MODELS = [
    "MCLamportMutex",
    "Barriers",
    "MCVoting",
    "MCBinarySearch",
    "MCDisruptor_MPMC",
    "PaxosCommit",
    "EWD998Small",
    "MCbtree",
    "FastPaxos",
    "SpanTree",
    "cf1s_folklore",
    "TLCSailfish1",
]
IMMEDIATE_CHECKERS = {
    "tiger-tla",
    "tlx-head",
    "warpspec-cold",
    "tla-next",
    "manyan",
    "everystate",
    "fasttlc",
    "taehoon-tlc-rs",
    "diodor",
    "irontla",
    "tla-mc",
    "kripke",
    "bbcvc-tla-rs",
    "tlaplusplus",
    "tlago",
    "tla-go",
}

# Bug gates: (model, expected exit code, expected `ttla -json` status, what it guards).
# Java TLC v1.8.0 and ttla v0.10.0 both exit 11 on DeadlockGate (4 distinct states) and 13 on
# LivenessGate (2 distinct states); verified live on 2026-12-09.
BUG_GATES = (
    ("Store", 12, "invariant", "safety invariant"),
    ("DeadlockGate", 11, "deadlock", "deadlock (no silent `-deadlock`)"),
    ("LivenessGate", 13, "property", "temporal PROPERTIES (no silent skip)"),
)
GATE_EXPECTED_RC = {name: rc for name, rc, _st, _what in BUG_GATES}
ALL_GATE_MODELS = [name for name, _rc, _st, _what in BUG_GATES]
LEGACY_GATE_MODELS = ["Store"]
EXPANDED_GATE_MODELS = ("DeadlockGate", "LivenessGate")

# Informational FuzzTLA differential-conformance annotations. Only verified facts go here:
# tiger-tla from tools/fuzztla/REPORT.md (Wave 25), others from the abstract of Konnov,
# "Who Checks the Model Checkers: Hardened Testing of TLA+ Tools", arXiv:2612.06013
# (2026-12-03). Any checker not listed renders as "—". Never add a number you did not verify.
FUZZTLA_PAPER = "[arXiv:2612.06013](https://arxiv.org/abs/2612.06013)"
FUZZTLA_CONFORMANCE = {
    "tiger-tla": (
        "0 wrong verdicts across 5 local campaigns (2,650+ specs), 725 official conformance cases "
        "([`tools/fuzztla/REPORT.md`](../tools/fuzztla/REPORT.md)), and 974/975 agree / 0 wrong verdicts / "
        "0 crashes on 1,000 upstream FuzzTLA v0.10.1 samples "
        "([PR #479](https://github.com/tlaplus/model-checker-hardening/pull/479))"
    ),
    "java-tlc": f"FuzzTLA found 4 defects causing incorrect verdicts in TLC, Aug–Dec 2026 ({FUZZTLA_PAPER})",
    "manyan": f"FuzzTLA found 21 issues in Manyan, 1 causing incorrect verdicts ({FUZZTLA_PAPER})",
    "everystate": "4 FuzzTLA findings filed in `tlaplus/model-checker-hardening` (closed in v0.4.7, PR #478)",
    "warpspec-cold": "8 FuzzTLA findings filed in `tlaplus/model-checker-hardening` (5 closed, 3 open at `e9becb8b`, PR #475)",
    "warpspec-warm": "8 FuzzTLA findings filed in `tlaplus/model-checker-hardening` (5 closed, 3 open at `e9becb8b`, PR #475)",
    "tlx-head": "10 FuzzTLA findings filed in `tlaplus/model-checker-hardening` (6 closed, 4 open at `ca9b3ae`, PR #470)",
}

PACK_INCLUDE_PATHS = [
    "build.zig",
    "build.zig.zon",
    "include",
    "src",
    "tools",
    "examples/fast-suite",
    "examples/bench-gates",
    "examples/tlaplus-examples",
    "examples/community-modules",
]

REMOTE_RUNNER_PY = r'''#!/usr/bin/env python3
"""Remote Boat VM benchmark runner for tiger-tla + same-machine rivals."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
import time

WORK = Path("/home/user/bench_work")
B = WORK / "bin"
REPOS = WORK / "repos"
EX = WORK / "examples"
CM = EX / "community-modules"

DISTINCT_PATTERNS = [
    re.compile(r"([0-9][0-9,]*)\s+distinct states\s+found", re.I),
    re.compile(r"distinct_states[\"':=\s]+([0-9][0-9,]*)", re.I),
    re.compile(r"distinct:\s*([0-9][0-9,]*)", re.I),
    re.compile(r"found\s+([0-9][0-9,]*)\s+distinct\s+states", re.I),
]
GENERATED_PATTERNS = [
    re.compile(r"([0-9][0-9,]*)\s+states?\s+generated", re.I),
    re.compile(r"generated_states[\"':=\s]+([0-9][0-9,]*)", re.I),
]
SPOCK_DISTINCT_RE = re.compile(r"([0-9][0-9,]*)\s+distinct\s+states", re.I)

CRASH_MARKERS = (
    "panic:",
    "panicked at",
    "reached unreachable",
    "segmentation fault",
    "aborted (core dumped)",
)

FAST_SUITE = [
    ("Pipeline36", "fast-suite/Pipeline36/Pipeline36.tla", "fast-suite/Pipeline36/Pipeline36.cfg", 20, 0, 4209),
    ("Commit", "fast-suite/Commit/Commit.tla", "fast-suite/Commit/Commit.cfg", 20, 0, 282251),
    ("GameOfLife", "fast-suite/GameOfLife/GameOfLife.tla", "fast-suite/GameOfLife/GameOfLife.cfg", 20, 0, 65536),
    ("Philosophers", "fast-suite/Philosophers/Philosophers.tla", "fast-suite/Philosophers/Philosophers.cfg", 20, 0, 128889),
    ("Queue", "fast-suite/Queue/Queue.tla", "fast-suite/Queue/Queue.cfg", 20, 0, 44044),
    ("Store", "fast-suite/Store/Store.tla", "fast-suite/Store/Store.cfg", 20, 12, None),
    # Expanded bug gates: a checker that silently disables deadlock checking or skips
    # temporal PROPERTIES reports rc=0 here and is disqualified.
    ("DeadlockGate", "bench-gates/DeadlockGate.tla", "bench-gates/DeadlockGate.cfg", 20, 11, None),
    ("LivenessGate", "bench-gates/LivenessGate.tla", "bench-gates/LivenessGate.cfg", 20, 13, None),
]
GATE_STATUS = {"Store": "invariant", "DeadlockGate": "deadlock", "LivenessGate": "property"}

EXAMPLES_SUITE = [
    ("MCLamportMutex", "tlaplus-examples/lamport_mutex/MCLamportMutex.tla", "tlaplus-examples/lamport_mutex/MCLamportMutex.cfg", 30, 0, 724274),
    ("Barriers", "tlaplus-examples/barriers/Barriers.tla", "tlaplus-examples/barriers/Barriers.cfg", 30, 0, 29279),
    ("MCVoting", "tlaplus-examples/PaxosHowToWinATuringAward/MCVoting.tla", "tlaplus-examples/PaxosHowToWinATuringAward/MCVoting.cfg", 30, 0, 6752),
    ("MCBinarySearch", "tlaplus-examples/LoopInvariance/MCBinarySearch.tla", "tlaplus-examples/LoopInvariance/MCBinarySearch.cfg", 30, 0, 27953),
    ("MCDisruptor_MPMC", "tlaplus-examples/Disruptor/MCDisruptor_MPMC.tla", "tlaplus-examples/Disruptor/MCDisruptor_MPMC.cfg", 30, 0, 112929),
    ("PaxosCommit", "tlaplus-examples/transaction_commit/PaxosCommit.tla", "tlaplus-examples/transaction_commit/PaxosCommit.cfg", 30, 0, 1321761),
    ("EWD998Small", "tlaplus-examples/ewd998/EWD998.tla", "tlaplus-examples/ewd998/EWD998Small.cfg", 30, 0, 1520618),
    ("MCbtree", "tlaplus-examples/btree/MCbtree.tla", "tlaplus-examples/btree/MCbtree.cfg", 30, 0, 374727),
    ("FastPaxos", "tlaplus-examples/SimplifiedFastPaxos/FastPaxos.tla", "tlaplus-examples/SimplifiedFastPaxos/FastPaxos.cfg", 30, 0, 25617),
    ("SpanTree", "tlaplus-examples/SpanningTree/SpanTree.tla", "tlaplus-examples/SpanningTree/SpanTree.cfg", 30, 0, 1236),
    ("cf1s_folklore", "tlaplus-examples/cf1s-folklore/cf1s_folklore.tla", "tlaplus-examples/cf1s-folklore/cf1s_folklore.cfg", 30, 0, 2057174),
    ("TLCSailfish1", "tlaplus-examples/dag-consensus/TLCSailfish1.tla", "tlaplus-examples/dag-consensus/TLCSailfish1.cfg", 30, 0, 109604),
]

FOCUS_1W_MODELS = [
    ("MCbtree", "tlaplus-examples/btree/MCbtree.tla", "tlaplus-examples/btree/MCbtree.cfg", 45, 0, 374727),
    ("FastPaxos", "tlaplus-examples/SimplifiedFastPaxos/FastPaxos.tla", "tlaplus-examples/SimplifiedFastPaxos/FastPaxos.cfg", 45, 0, 25617),
    ("cf1s_folklore", "tlaplus-examples/cf1s-folklore/cf1s_folklore.tla", "tlaplus-examples/cf1s-folklore/cf1s_folklore.cfg", 60, 0, 2057174),
    ("TLCSailfish1", "tlaplus-examples/dag-consensus/TLCSailfish1.tla", "tlaplus-examples/dag-consensus/TLCSailfish1.cfg", 90, 0, 109604),
]

SPOCK_PAIRS = [
    ("MCLamportMutex", "specs/lamport_mutex.spock", "three_procs", 0, 724274),
    ("Barriers", "specs/barriers.spock", "six", 0, 29279),
    ("MCVoting", "specs/voting.spock", "three_ballots", 0, 6752),
    ("MCBinarySearch", "specs/binary_search.spock", "five_values", 0, 27953),
    ("GameOfLife", "specs/game_of_life.spock", "four_by_four", 0, 65536),
    ("MCDisruptor_MPMC", "specs/disruptor_mpmc.spock", "mpmc", 0, 112929),
    ("PaxosCommit", "specs/paxos_commit.spock", "two_rms", 0, 1321761),
    ("EWD998Small", "specs/ewd998.spock", "small", 0, 1520618),
    ("MCbtree", "specs/btree.spock", "mc", 0, 374727),
    ("FastPaxos", "specs/fast_paxos.spock", "four_replicas", 0, 25617),
    ("SpanTree", "specs/span_tree.spock", "five_nodes", 0, 1236),
    ("cf1s_folklore", "specs/cf1s_folklore.spock", "four_procs", 0, 2057174),
    ("TLCSailfish1", "specs/sailfish.spock", "three_nodes", 0, 109604),
]

PROFILES = {
    "tiger-only": {
        "suite1_8w": ["tiger-tla"],
        "suite1_1w": ["tiger-tla"],
        "suite2_8w": ["tiger-tla"],
        "spock": False,
    },
    "anchor": {
        "suite1_8w": ["tiger-tla", "tla-next"],
        "suite1_1w": ["tiger-tla", "tla-next"],
        "suite2_8w": ["tiger-tla", "tla-next"],
        "spock": False,
    },
    "core": {
        "suite1_8w": ["tiger-tla", "tlx-head", "warpspec-cold", "fasttlc", "tla-next", "everystate", "manyan", "tla-mc", "diodor", "taehoon-tlc-rs"],
        "suite1_1w": ["tiger-tla", "tlx-head", "warpspec-cold", "fasttlc", "tla-next", "everystate", "manyan", "diodor"],
        "suite2_8w": ["tiger-tla", "tlx-head", "warpspec-cold", "tla-next", "manyan", "everystate", "fasttlc", "tla-mc", "taehoon-tlc-rs", "diodor"],
        "spock": False,
    },
    "rivals": {
        "suite1_8w": ["tiger-tla", "tlx-head", "warpspec-cold", "warpspec-warm", "irontla", "fasttlc", "tla-next", "everystate", "manyan", "tla-mc", "diodor", "taehoon-tlc-rs"],
        "suite1_1w": ["tiger-tla", "tlx-head", "warpspec-cold", "irontla", "fasttlc", "tla-next", "everystate", "manyan", "tla-mc", "diodor"],
        "suite2_8w": ["tiger-tla", "tlx-head", "warpspec-cold", "warpspec-warm", "irontla", "tla-next", "manyan", "everystate", "fasttlc", "tla-mc", "taehoon-tlc-rs", "diodor"],
        "spock": True,
    },
    "full": {
        "suite1_8w": ["tiger-tla", "tlx-head", "warpspec-cold", "warpspec-warm", "irontla", "fasttlc", "tla-next", "everystate", "manyan", "tla-mc", "diodor", "taehoon-tlc-rs", "java-tlc"],
        "suite1_1w": ["tiger-tla", "tlx-head", "warpspec-cold", "irontla", "fasttlc", "tla-next", "everystate", "manyan", "tla-mc", "diodor"],
        "suite2_8w": ["tiger-tla", "tlx-head", "warpspec-cold", "warpspec-warm", "irontla", "tla-next", "manyan", "everystate", "fasttlc", "tla-mc", "taehoon-tlc-rs", "diodor", "java-tlc"],
        "spock": True,
    },
}


def parse_counts(text: str):
    distinct = None
    generated = None
    for pat in DISTINCT_PATTERNS:
        m = pat.findall(text)
        if m:
            distinct = int(m[-1].replace(",", ""))
            break
    if distinct is None:
        m = SPOCK_DISTINCT_RE.findall(text)
        if m:
            distinct = int(m[-1].replace(",", ""))
    for pat in GENERATED_PATTERNS:
        m = pat.findall(text)
        if m:
            generated = int(m[-1].replace(",", ""))
            break
    return distinct, generated


def hw_metadata() -> dict:
    uname = subprocess.run(["uname", "-srm"], capture_output=True, text=True).stdout.strip()
    nproc = subprocess.run(["nproc"], capture_output=True, text=True).stdout.strip()
    lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    cpu_model = next(
        (ln.split(":", 1)[1].strip() for ln in lscpu.splitlines() if ln.startswith("Model name:")),
        "unknown",
    )
    mem = subprocess.run(["free", "-m"], capture_output=True, text=True).stdout.splitlines()
    ram_mb = int(mem[1].split()[1]) if len(mem) > 1 else None
    return {"uname": uname, "cpu_model": cpu_model, "vcpus": int(nproc), "ram_mb": ram_mb}


_TIGER_HELP: str | None = None


def tiger_help() -> str:
    global _TIGER_HELP
    if _TIGER_HELP is None:
        exe = B / "tiger-tla"
        if not exe.exists():
            _TIGER_HELP = ""
        else:
            p = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=30)
            _TIGER_HELP = (p.stdout or "") + "\n" + (p.stderr or "")
    return _TIGER_HELP


def aot_supported() -> bool:
    return re.search(r"(^|\s)--aot(\s|$|=|,)", tiger_help(), re.M) is not None


def aot_cache_flag():
    for flag in ("--aot-cache-dir", "--aot-cache"):
        if re.search(rf"(^|\s){re.escape(flag)}(\s|=)", tiger_help(), re.M):
            return flag
    return None


def checker_available(checker: str) -> bool:
    if checker == "tiger-tla-aot":
        return (B / "tiger-tla").exists() and aot_supported()
    if checker == "java-tlc":
        return (B / "tla2tools.jar").exists() and shutil.which("java") is not None
    if checker in ("warpspec-cpu", "warpspec-cold", "warpspec-warm"):
        return (B / "warpspec").exists()
    return (B / checker).exists()


def build_cmd(checker: str, tla: Path, cfg: Path, workers: int, workdir: Path, cache_dir: Path | None = None):
    env = dict(os.environ)
    env["PATH"] = f"/usr/bin:/bin:/usr/local/bin:{B}"
    cm = str(CM)
    tla_s, cfg_s = str(tla), str(cfg)
    if checker == "tiger-tla":
        return [str(B / "tiger-tla"), "-workers", str(workers), f"-DTLA-Library={cm}", "-config", cfg_s, tla_s], env
    if checker in ("tiger-tla-aot", "tiger-tla-aot-cold"):
        cmd = [str(B / "tiger-tla"), "--aot"]
        if checker == "tiger-tla-aot-cold":
            cmd.append("--no-aot-cache")
        if cache_dir is not None:
            flag = aot_cache_flag()
            if flag:
                cmd += [flag, str(cache_dir)]
            # Keep any default (XDG / cwd-relative) AOT cache inside the fresh per-model dir.
            env["XDG_CACHE_HOME"] = str(cache_dir)
        cmd += ["-workers", str(workers), f"-DTLA-Library={cm}", "-config", cfg_s, tla_s]
        return cmd, env
    if checker == "fasttlc":
        return [str(B / "fasttlc"), "-workers", str(workers), f"-DTLA-Library={cm}", "-config", cfg_s, tla_s], env
    if checker == "everystate":
        return [str(B / "everystate"), "-workers", str(workers), f"-DTLA-Library={cm}", "-config", cfg_s, tla_s], env
    if checker == "tla-next":
        return [str(B / "tla-next"), f"-DTLA-Library={cm}", "tlc2.TLC", "-workers", str(workers), "-config", cfg_s, tla_s], env
    if checker == "manyan":
        return [str(B / "manyan"), "-workers", str(workers), f"-DTLA-Library={cm}", "-config", cfg_s, tla_s], env
    if checker == "taehoon-tlc-rs":
        return [str(B / "taehoon-tlc-rs"), "--lib", cm, "tlc", "-workers", str(workers), "-config", cfg_s, tla_s], env
    if checker == "diodor":
        return [str(B / "diodor"), "check", "--fingerprint", "-w", str(workers), "-I", cm, "-c", cfg_s, tla_s], env
    if checker == "irontla":
        env["TLA_LIBRARY"] = cm
        return [str(B / "irontla"), "-workers", str(workers), "-config", cfg_s, tla_s], env
    if checker == "tlx-head":
        return [str(B / "tlx-head"), "check", "-tlc", tla_s, "-config", cfg_s, "-workers", str(workers), "-I", cm], env
    if checker == "tla-mc":
        return [str(B / "tla-mc"), "-workers", str(workers), "-lib", cm, "-config", cfg_s, tla_s], env
    if checker == "warpspec-cold":
        return [str(B / "warpspec"), "check", "--cpu", "--no-cache", "--threads", str(workers), "--lib", cm, tla_s, cfg_s], env
    if checker in ("warpspec-cpu", "warpspec-warm"):
        cmd = [str(B / "warpspec"), "check", "--cpu", "--threads", str(workers), "--lib", cm]
        if cache_dir:
            cmd += ["--cache-dir", str(cache_dir)]
        cmd += [tla_s, cfg_s]
        return cmd, env
    if checker == "java-tlc":
        cp = str(B / "tla2tools.jar")
        if (B / "CommunityModules-deps.jar").exists():
            cp += ":" + str(B / "CommunityModules-deps.jar")
        return [
            "/usr/bin/java",
            f"-DTLA-Library={cm}",
            "-cp", cp,
            "tlc2.TLC",
            "-workers", str(workers),
            "-metadir", str(workdir / "metadir"),
            "-config", cfg_s,
            tla_s,
        ], env
    raise ValueError(f"unknown checker {checker}")


def run_once(cmd: list[str], env: dict, cwd: Path, timeout_s: int, measure_rss: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix="bench_run_") as td:
        td_path = Path(td)
        rss_file = td_path / "rss.txt"
        exec_cmd = ["/usr/bin/time", "-o", str(rss_file), "-f", "%M"] + cmd if measure_rss else cmd
        t0 = time.perf_counter()
        try:
            p = subprocess.run(
                exec_cmd,
                cwd=str(cwd),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            out = (p.stdout or "") + "\n" + (p.stderr or "")
            low = out.lower()
            panicked = any(m in low for m in CRASH_MARKERS)
            distinct, generated = parse_counts(out)
            rss_mb = None
            if measure_rss and rss_file.exists():
                try:
                    kb = int(rss_file.read_text().strip().splitlines()[-1])
                    rss_mb = round(kb / 1024.0, 2)
                except Exception:
                    pass
            return {
                "ok": (p.returncode in (0, 10, 11, 12, 13)) and not panicked,
                "rc": p.returncode,
                "timed_out": False,
                "panicked": panicked,
                "ms": round(ms, 2),
                "rss_mb": rss_mb,
                "distinct": distinct,
                "generated": generated,
                "aot_declined": any(
                    "ttla --aot:" in ln and "using the default engine" in ln
                    for ln in (p.stderr or "").splitlines()
                ),
                "tail": "\n".join([ln.strip() for ln in out.splitlines() if ln.strip()][-3:])[:220],
            }
        except subprocess.TimeoutExpired:
            ms = (time.perf_counter() - t0) * 1000.0
            return {
                "ok": False,
                "rc": None,
                "timed_out": True,
                "panicked": False,
                "ms": round(ms, 2),
                "rss_mb": None,
                "distinct": None,
                "generated": None,
                "tail": f"timeout > {timeout_s}s",
            }


def run_checker_once(checker: str, tla: Path, cfg: Path, workers: int, timeout_s: int,
                     cache_dir: Path | None = None, measure_rss: bool = False,
                     cwd: Path | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix="bench_wd_") as wd:
        cmd, env = build_cmd(checker, tla, cfg, workers, Path(wd), cache_dir=cache_dir)
        return run_once(cmd, env, cwd or tla.parent, timeout_s, measure_rss=measure_rss)


def judge(r: dict, exp_rc, exp_distinct):
    if not r["ok"]:
        return ("timeout" if r["timed_out"] else ("panic" if r["panicked"] else "error")), r["tail"]
    if r["rc"] != exp_rc:
        return "verdict_mismatch", f"rc={r['rc']} != expected {exp_rc}"
    if exp_distinct is not None and r["distinct"] != exp_distinct:
        return "count_mismatch", f"distinct={r['distinct']} != expected {exp_distinct}"
    return "pass", ""


def run_aot_suite(models, workers: int, rounds: int, cache_root: Path, tag: str) -> dict:
    """Bucket 2A tiger-tla-aot: Cold (--aot --no-aot-cache) vs Warm (--aot, primed cache).

    Per model: a fresh cache dir, one populate pass (`prime_ms`), then `rounds` interleaved
    cold/warm runs. Every run is a new process, so the visited set always starts empty; only
    the compiled-spec cache survives between warm runs. A model passes only if BOTH the cold
    and the warm run match the oracle verdict and distinct-state count.
    """
    out = {}
    if not checker_available("tiger-tla-aot"):
        return out
    for name, tla_rel, cfg_rel, to, exp_rc, exp_distinct in models:
        tla, cfg = EX / tla_rel, EX / cfg_rel
        cdir = cache_root / "tiger-tla-aot" / f"{tag}-{workers}w" / name
        cold_dir = cache_root / "tiger-tla-aot" / f"{tag}-{workers}w" / f"{name}-cold"
        for d in (cdir, cold_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        prime = run_checker_once("tiger-tla-aot", tla, cfg, workers, max(to, 90), cache_dir=cdir, cwd=cdir)
        st, note = judge(prime, exp_rc, exp_distinct)
        if st != "pass":
            out[name] = {"status": st, "ms": None, "cold_ms": None, "prime_ms": prime["ms"], "rss_mb": None,
                         "distinct": prime["distinct"], "generated": prime["generated"], "rc": prime["rc"],
                         "aot_declined": bool(prime.get("aot_declined")),
                         "note": f"populate: {note}"}
            print(f"  AOT  {name:18} populate {st}", flush=True)
            continue
        warm_ms, cold_ms, last_warm, failure = [], [], prime, None
        declined = bool(prime.get("aot_declined"))
        for rnd in range(rounds):
            cold = run_checker_once(
                "tiger-tla-aot-cold", tla, cfg, workers, max(to, 90), cache_dir=cold_dir, cwd=cold_dir
            )
            declined = declined or bool(cold.get("aot_declined"))
            c_st, c_note = judge(cold, exp_rc, exp_distinct)
            if c_st != "pass":
                failure = (c_st, f"cold: {c_note}", cold)
                break
            cold_ms.append(cold["ms"])
            warm = run_checker_once("tiger-tla-aot", tla, cfg, workers, to, cache_dir=cdir, cwd=cdir)
            declined = declined or bool(warm.get("aot_declined"))
            w_st, w_note = judge(warm, exp_rc, exp_distinct)
            if w_st != "pass":
                failure = (w_st, f"warm: {w_note}", warm)
                break
            warm_ms.append(warm["ms"])
            last_warm = warm
        if failure is not None:
            st, note, r = failure
            out[name] = {"status": st, "ms": None, "cold_ms": None, "prime_ms": prime["ms"], "rss_mb": None,
                         "distinct": r["distinct"], "generated": r["generated"], "rc": r["rc"],
                         "aot_declined": declined, "note": note}
            print(f"  AOT  {name:18} {st} {note[:70]}", flush=True)
            continue
        rss = run_checker_once("tiger-tla-aot", tla, cfg, workers, to, cache_dir=cdir, measure_rss=True, cwd=cdir)
        out[name] = {
            "status": "pass",
            "ms": round(statistics.median(warm_ms), 2),
            "runs_ms": warm_ms,
            "cold_ms": round(statistics.median(cold_ms), 2),
            "cold_runs_ms": cold_ms,
            "prime_ms": prime["ms"],
            "rss_mb": rss["rss_mb"],
            "distinct": last_warm["distinct"],
            "generated": last_warm["generated"],
            "rc": last_warm["rc"],
            "aot_declined": declined,
            "note": "declined->default" if declined else "",
        }
        tag_dec = " (declined->default)" if declined else ""
        print(f"  AOT  {name:18} pass warm={out[name]['ms']}ms cold={out[name]['cold_ms']}ms{tag_dec}", flush=True)
    return out


def run_suite(checkers: list[str], models, workers: int, rounds: int, cache_root: Path, tag: str) -> dict:
    # tiger-tla-aot has its own cold/warm protocol (run_aot_suite).
    active = [c for c in checkers if c != "tiger-tla-aot" and checker_available(c)]
    res = {chk: {} for chk in active}
    cold_map: dict[tuple[str, str], float | None] = {}
    failed_early: dict[tuple[str, str], dict] = {}
    runs_map: dict[tuple[str, str], list[float]] = {(c, m[0]): [] for c in active for m in models}
    last_map: dict[tuple[str, str], dict] = {}

    for warm_chk in ("warpspec-cpu", "warpspec-warm"):
        if workers == 8 and warm_chk in active:
            for name, tla_rel, cfg_rel, to, _, _ in models:
                tla, cfg = EX / tla_rel, EX / cfg_rel
                cdir = cache_root / warm_chk
                r_cold = run_checker_once(warm_chk, tla, cfg, workers, max(to, 90), cache_dir=cdir)
                cold_map[(warm_chk, name)] = r_cold["ms"] if r_cold["ok"] else None
                if not r_cold["ok"]:
                    st = "timeout" if r_cold["timed_out"] else ("panic" if r_cold["panicked"] else "error")
                    failed_early[(warm_chk, name)] = {
                        "status": st, "cold_ms": r_cold["ms"], "ms": None, "rss_mb": None,
                        "distinct": r_cold["distinct"], "generated": r_cold["generated"],
                        "rc": r_cold["rc"], "note": r_cold["tail"],
                    }
                    print(f"  COLD {warm_chk:16} {name:18} {st} ({r_cold['ms']}ms)", flush=True)
                else:
                    print(f"  COLD {warm_chk:16} {name:18} ok ({r_cold['ms']}ms)", flush=True)

    for rnd in range(rounds):
        print(f"\n=== {tag} ({workers}w) Round {rnd + 1}/{rounds} ===", flush=True)
        for name, tla_rel, cfg_rel, to, _, _ in models:
            tla, cfg = EX / tla_rel, EX / cfg_rel
            for chk in active:
                if (chk, name) in failed_early:
                    continue
                cdir = (cache_root / chk) if chk in ("warpspec-cpu", "warpspec-warm") else None
                eff_to = max(to, 45) if chk == "java-tlc" and name in ("PaxosCommit", "cf1s_folklore") else to
                r = run_checker_once(chk, tla, cfg, workers, eff_to, cache_dir=cdir)
                last_map[(chk, name)] = r
                if not r["ok"]:
                    st = "timeout" if r["timed_out"] else ("panic" if r["panicked"] else "error")
                    failed_early[(chk, name)] = {
                        "status": st, "cold_ms": cold_map.get((chk, name)), "ms": None, "rss_mb": None,
                        "distinct": r["distinct"], "generated": r["generated"],
                        "rc": r["rc"], "note": r["tail"],
                    }
                    print(f"  R{rnd+1} {chk:16} {name:18} {st:10} {r['tail'][:70]}", flush=True)
                else:
                    runs_map[(chk, name)].append(r["ms"])

    print(f"\n=== {tag} ({workers}w) Summary & RSS ===", flush=True)
    for name, tla_rel, cfg_rel, to, exp_rc, exp_distinct in models:
        tla, cfg = EX / tla_rel, EX / cfg_rel
        for chk in active:
            if (chk, name) in failed_early:
                res[chk][name] = failed_early[(chk, name)]
                continue
            last = last_map[(chk, name)]
            times = runs_map[(chk, name)]
            status = "pass"
            note = ""
            if last["rc"] != exp_rc:
                status = "verdict_mismatch"
                note = f"rc={last['rc']} != expected {exp_rc}"
            elif exp_distinct is not None and last["distinct"] != exp_distinct:
                status = "count_mismatch"
                note = f"distinct={last['distinct']} != expected {exp_distinct}"
            cdir = (cache_root / chk) if chk in ("warpspec-cpu", "warpspec-warm") else None
            rss_run = (
                run_checker_once(chk, tla, cfg, workers, to, cache_dir=cdir, measure_rss=True)
                if status == "pass"
                else {"rss_mb": None}
            )
            res[chk][name] = {
                "status": status,
                "ms": round(statistics.median(times), 2),
                "runs_ms": times,
                "cold_ms": cold_map.get((chk, name)),
                "rss_mb": rss_run["rss_mb"],
                "distinct": last["distinct"],
                "generated": last["generated"],
                "rc": last["rc"],
                "note": note,
            }
            print(
                f"  {chk:16} {name:18} {status:15} med={res[chk][name]['ms']}ms rss={rss_run['rss_mb']}MB {note}",
                flush=True,
            )
    return res


def run_spock_suite(rounds: int) -> dict:
    out = {}
    spock_bin = B / "spock"
    spock_dir = REPOS / "spock"
    if not spock_bin.exists() or not spock_dir.exists():
        return out
    for name, spock_rel, model_name, exp_rc, exp_distinct in SPOCK_PAIRS:
        times = []
        last = None
        cmd = [str(spock_bin), "check", "--no-cache", "--workers", "8", "--model", model_name, str(spock_dir / spock_rel)]
        for _ in range(rounds):
            r = run_once(cmd, dict(os.environ), spock_dir, 60, measure_rss=False)
            last = r
            if not r["ok"]:
                break
            times.append(r["ms"])
        if not last or not last["ok"]:
            out[name] = {
                "status": "timeout" if (last and last["timed_out"]) else "error",
                "ms": None, "rss_mb": None, "distinct": last["distinct"] if last else None,
                "rc": last["rc"] if last else None, "note": last["tail"] if last else "",
            }
            print(f"  SPOCK {name:18} FAIL", flush=True)
            continue
        status = "pass"
        note = ""
        if last["rc"] != exp_rc:
            status = "verdict_mismatch"
            note = f"rc={last['rc']} != {exp_rc}"
        elif exp_distinct is not None and last["distinct"] != exp_distinct:
            status = "count_mismatch"
            note = f"distinct={last['distinct']} != {exp_distinct}"
        rss_run = run_once(cmd, dict(os.environ), spock_dir, 60, measure_rss=True) if status == "pass" else {"rss_mb": None}
        out[name] = {
            "status": status,
            "ms": round(statistics.median(times), 2),
            "runs_ms": times,
            "rss_mb": rss_run["rss_mb"],
            "distinct": last["distinct"],
            "rc": last["rc"],
            "note": note,
        }
        print(f"  SPOCK {name:18} {status:14} med={out[name]['ms']}ms rss={out[name]['rss_mb']}MB", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=list(PROFILES.keys()), default="core")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--focus-1w", action="store_true")
    ap.add_argument("--out", default=str(WORK / "run_result.json"))
    args = ap.parse_args()

    prof = PROFILES[args.profile]
    hw = hw_metadata()
    print("Hardware:", hw, flush=True)

    vers = json.loads((WORK / "rivals_versions.json").read_text()) if (WORK / "rivals_versions.json").exists() else {}
    zig_ver = subprocess.run([str(Path.home() / ".local/bin/zig"), "version"], capture_output=True, text=True).stdout.strip()
    vers["tiger-tla"] = {"version": "working-tree", "lang": "Zig", "mode": "immediate", "zig": zig_ver}

    cache_root = Path("/tmp/tla_bench_caches")
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True)

    suite1_8w = run_suite(prof["suite1_8w"], FAST_SUITE, 8, args.rounds, cache_root, "suite1")
    suite1_1w = run_suite(prof["suite1_1w"], FAST_SUITE, 1, args.rounds, cache_root, "suite1")
    suite2_8w = run_suite(prof["suite2_8w"], EXAMPLES_SUITE, 8, args.rounds, cache_root, "suite2")

    # Bucket 2A hook: only when the built ttla advertises --aot.
    if aot_supported():
        print("\n=== tiger-tla-aot (Bucket 2A: cold --aot --no-aot-cache vs warm --aot) ===", flush=True)
        vers["tiger-tla-aot"] = {
            "version": "working-tree", "lang": "Zig (AOT)", "mode": "aot_cached", "zig": zig_ver,
            "cold": "--aot --no-aot-cache", "warm": "--aot (fresh per-model cache, primed once)",
            "aot_cache_flag": aot_cache_flag(),
        }
        suite1_8w["tiger-tla-aot"] = run_aot_suite(FAST_SUITE, 8, args.rounds, cache_root, "suite1")
        suite2_8w["tiger-tla-aot"] = run_aot_suite(EXAMPLES_SUITE, 8, args.rounds, cache_root, "suite2")
    else:
        print("\nNote: ttla --help does not advertise --aot; skipping tiger-tla-aot (Bucket 2A).", flush=True)
    suite2_1w_focus = (
        run_suite(["tiger-tla"], FOCUS_1W_MODELS, 1, 2, cache_root, "suite2-focus")
        if args.focus_1w
        else {}
    )
    suite3_spock = run_spock_suite(args.rounds) if prof["spock"] else {}

    oracles = {
        "fast": {m[0]: {"rc": m[4], "distinct": m[5]} for m in FAST_SUITE},
        "examples": {m[0]: {"rc": m[4], "distinct": m[5]} for m in EXAMPLES_SUITE},
        "gates": {m[0]: {"rc": m[4], "status": GATE_STATUS[m[0]]} for m in FAST_SUITE if m[0] in GATE_STATUS},
    }
    data = {
        "profile": args.profile,
        "rounds": args.rounds,
        "hardware": hw,
        "versions": vers,
        "oracles": oracles,
        "suite1_8w": suite1_8w,
        "suite1_1w": suite1_1w,
        "suite2_8w": suite2_8w,
        "suite2_1w_focus": suite2_1w_focus,
        "suite3_spock": suite3_spock,
    }
    Path(args.out).write_text(json.dumps(data, indent=2) + "\n")
    print(f"\nWrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
'''


def sh(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, check=check)


def git_info() -> tuple[str, bool]:
    sha = sh(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT).stdout.strip()
    dirty = bool(sh(["git", "status", "--porcelain", "--", "src", "build.zig", "build.zig.zon"], cwd=REPO_ROOT).stdout.strip())
    return sha, dirty


def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and v > 0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def summarize_raw(raw: dict, tlc_fallback: dict | None = None) -> dict:
    s1_8 = raw.get("suite1_8w", {})
    s1_1 = raw.get("suite1_1w", {})
    s2_8 = raw.get("suite2_8w", {})
    t1_8 = s1_8.get("tiger-tla", {})
    t1_1 = s1_1.get("tiger-tla", {})
    t2_8 = s2_8.get("tiger-tla", {})

    def suite_stats(cells: dict, models: list[str]):
        passed = [m for m in models if cells.get(m, {}).get("status") == "pass" and cells[m].get("ms") is not None]
        tot = round(sum(cells[m]["ms"] for m in passed), 2) if passed else None
        rss = max((cells[m]["rss_mb"] for m in passed if cells[m].get("rss_mb") is not None), default=None)
        return len(passed), tot, rss

    s1_8_pass, s1_8_ms, s1_8_rss = suite_stats(t1_8, EXHAUSTIVE_FAST_MODELS)
    s1_1_pass, s1_1_ms, s1_1_rss = suite_stats(t1_1, EXHAUSTIVE_FAST_MODELS)
    s2_8_pass, s2_8_ms, s2_8_rss = suite_stats(t2_8, SUITE2_MODELS)

    store_cell = t1_8.get("Store", {})
    store_rc = store_cell.get("rc")
    store_ms = store_cell.get("ms")
    gates_enforced, gates_strict = run_gate_models(raw)

    tlc_cells = s2_8.get("java-tlc") or (tlc_fallback or {})
    ratios = []
    for m in SUITE2_MODELS:
        tc = t2_8.get(m, {})
        jc = tlc_cells.get(m, {})
        if tc.get("status") == "pass" and tc.get("ms") and jc.get("status") == "pass" and jc.get("ms"):
            ratios.append(jc["ms"] / tc["ms"])
    gm_tlc = round(geomean(ratios), 2) if ratios else None

    imm_full_pass = []
    rivals_s2: dict[str, float] = {}
    for chk, cells in s2_8.items():
        p_cnt, p_ms, _ = suite_stats(cells, SUITE2_MODELS)
        if p_cnt == len(SUITE2_MODELS) and p_ms is not None:
            if chk != "tiger-tla":
                rivals_s2[chk] = p_ms
            if chk in IMMEDIATE_CHECKERS:
                imm_full_pass.append((p_ms, chk))
    imm_full_pass.sort()
    rank = next((i + 1 for i, (_, c) in enumerate(imm_full_pass) if c == "tiger-tla"), None)

    tiger_models = {m: t2_8.get(m, {}).get("ms") for m in SUITE2_MODELS}
    focus_raw = raw.get("suite2_1w_focus", {}).get("tiger-tla", {})
    focus_ms = {m: cell.get("ms") for m, cell in focus_raw.items() if cell.get("status") == "pass"}

    summary = {
        "suite1_8w_pass": s1_8_pass,
        "suite1_8w_total_ms": s1_8_ms,
        "suite1_8w_peak_rss_mb": s1_8_rss,
        "suite1_1w_pass": s1_1_pass,
        "suite1_1w_total_ms": s1_1_ms,
        "suite1_1w_peak_rss_mb": s1_1_rss,
        "store_bug_rc": store_rc,
        "store_bug_ms": store_ms,
        "suite2_8w_pass": s2_8_pass,
        "suite2_8w_total_ms": s2_8_ms,
        "suite2_8w_peak_rss_mb": s2_8_rss,
        "suite2_geomean_vs_tlc": gm_tlc,
        "suite2_immediate_rank": rank,
        "suite2_immediate_total": len(imm_full_pass),
        "rivals_suite2_8w_ms": rivals_s2,
        "tiger_suite2_models_ms": tiger_models,
        "tiger_suite2_1w_focus_ms": focus_ms,
    }
    if gates_strict:
        # Only runs that actually recorded the expanded gates get these keys (Runs 1-16 don't).
        summary["gates_enforced"] = gates_enforced
        summary["deadlock_gate_rc"] = t1_8.get("DeadlockGate", {}).get("rc")
        summary["deadlock_gate_ms"] = t1_8.get("DeadlockGate", {}).get("ms")
        summary["liveness_gate_rc"] = t1_8.get("LivenessGate", {}).get("rc")
        summary["liveness_gate_ms"] = t1_8.get("LivenessGate", {}).get("ms")
        summary["tiger_gates_ok"] = gates_for(t1_8, gates_enforced, True)[0]
    aot = s2_8.get("tiger-tla-aot")
    if aot:
        aot_pass, aot_ms, _ = suite_stats(aot, SUITE2_MODELS)
        cold = [aot[m].get("cold_ms") for m in SUITE2_MODELS if aot.get(m, {}).get("status") == "pass"]
        summary["aot_suite2_8w_pass"] = aot_pass
        summary["aot_suite2_8w_warm_ms"] = aot_ms
        summary["aot_suite2_8w_cold_ms"] = (
            round(sum(cold), 2) if cold and all(c is not None for c in cold) else None
        )
    return summary


def run_gate_models(raw: dict) -> tuple[list[str], bool]:
    """Return (bug gates enforced for this run, strict?).

    A run is *strict* iff it recorded DeadlockGate/LivenessGate (in the oracle table or in any
    Suite 1 cell). Strict runs enforce Store + DeadlockGate + LivenessGate in every bucket.
    Legacy runs (Runs 1-16) only ever had Store, enforced in Bucket 1A alone, and keep
    rendering exactly as they did when they were recorded.
    """
    oracles = raw.get("oracles", {})
    recorded = any(g in oracles.get("gates", {}) or g in oracles.get("fast", {}) for g in EXPANDED_GATE_MODELS)
    if not recorded:
        for suite in ("suite1_8w", "suite1_1w"):
            for cells in raw.get(suite, {}).values():
                if any(g in cells for g in EXPANDED_GATE_MODELS):
                    recorded = True
    if recorded:
        return list(ALL_GATE_MODELS), True
    return list(LEGACY_GATE_MODELS), False


def gate_cell_result(cells: dict, gate: str, strict: bool) -> tuple[bool, str, str | None]:
    """Return (ok, table text, failure reason or None) for one checker on one bug gate."""
    exp = GATE_EXPECTED_RC[gate]
    cell = cells.get(gate)
    if not strict:
        # Legacy (pre-expansion) formatting, byte-identical to Runs 1-16 output.
        sc = cell or {}
        if sc.get("rc") == exp:
            return True, f"rc={sc.get('rc')} ({sc.get('ms')} ms)", None
        return False, f"FAIL({sc.get('status')})", f"{gate}:{sc.get('status', 'fail')}"
    if cell is None:
        return False, "not run", f"{gate}:not run (expected rc={exp})"
    if cell.get("rc") == exp and cell.get("status") in (None, "pass"):
        return True, f"rc={cell.get('rc')} ({cell.get('ms')} ms)", None
    status = cell.get("status") or "fail"
    return False, f"FAIL({status}, rc={cell.get('rc')})", f"{gate}:{status} (rc={cell.get('rc')}, expected {exp})"


def gates_for(cells: dict, gates: list[str], strict: bool) -> tuple[bool, dict, list[str]]:
    texts, fails = {}, []
    for g in gates:
        ok, text, reason = gate_cell_result(cells, g, strict)
        texts[g] = text
        if not ok:
            fails.append(reason)
    return not fails, texts, fails


def checker_mode(chk: str, vers: dict) -> str:
    return vers.get(chk, {}).get("mode", "immediate" if chk in IMMEDIATE_CHECKERS else "other")


def is_oracle(chk: str, mode: str) -> bool:
    return chk == "java-tlc" or mode == "oracle"


def is_warm(chk: str, mode: str) -> bool:
    return mode in ("jit_cached", "aot_cached") or chk.endswith("-warm") or chk == "tiger-tla-aot"


def classify_suite1(s1_8: dict, vers: dict, gates: list[str], strict: bool) -> dict:
    """Bucket 1A classification: ranked / warm (2A) / did-not-qualify / pinned oracle."""
    out = {"qual": [], "warm": [], "disq": [], "oracle": None}
    for chk, cells in s1_8.items():
        passed = [m for m in EXHAUSTIVE_FAST_MODELS if cells.get(m, {}).get("status") == "pass" and cells[m].get("ms") is not None]
        tot = sum(cells[m]["ms"] for m in passed) if passed else None
        rss = max((cells[m]["rss_mb"] for m in passed if cells[m].get("rss_mb") is not None), default=None)
        fails = [f"{m}:{cells[m]['status']}" for m in EXHAUSTIVE_FAST_MODELS if cells.get(m, {}).get("status") != "pass"]
        gates_ok, gate_texts, gate_fails = gates_for(cells, gates, strict)
        fails.extend(gate_fails)
        mode = checker_mode(chk, vers)
        cold = [cells[m].get("cold_ms") for m in passed]
        rec = {
            "cnt": len(passed), "tot": tot if tot is not None else float("inf"), "chk": chk, "mode": mode,
            "rss": rss, "gates_ok": gates_ok, "gate_texts": gate_texts, "fails": fails,
            "store_s": gate_texts.get("Store", "—"),
            "cold_sum": round(sum(cold), 2) if cold and all(c is not None for c in cold) else None,
        }
        if is_oracle(chk, mode):
            out["oracle"] = rec
        elif is_warm(chk, mode):
            out["warm"].append(rec)
        elif len(passed) == len(EXHAUSTIVE_FAST_MODELS) and gates_ok:
            out["qual"].append(rec)
        else:
            out["disq"].append(rec)
    out["qual"].sort(key=lambda r: r["tot"])
    out["warm"].sort(key=lambda r: (-r["cnt"], r["tot"]))
    out["disq"].sort(key=lambda r: (-r["cnt"], r["tot"]))
    return out


def classify_suite2(s2: dict, s1_8: dict, vers: dict, tlc_cells: dict, gates: list[str], strict: bool) -> dict:
    """Bucket 1B classification. Strict runs also require every bug gate (from Suite 1 cells)."""
    out = {"qual": [], "warm": [], "disq": [], "oracle": None}
    for chk, cells in s2.items():
        passed = [m for m in SUITE2_MODELS if cells.get(m, {}).get("status") == "pass" and cells[m].get("ms") is not None]
        tot = sum(cells[m]["ms"] for m in passed) if passed else None
        ratios = [
            tlc_cells[m]["ms"] / cells[m]["ms"]
            for m in passed
            if tlc_cells.get(m, {}).get("status") == "pass" and tlc_cells[m].get("ms") and cells[m]["ms"] > 0
        ]
        gm = geomean(ratios)
        rss = max((cells[m]["rss_mb"] for m in passed if cells[m].get("rss_mb") is not None), default=None)
        fails = [f"{m}:{cells[m]['status']}" for m in SUITE2_MODELS if cells.get(m, {}).get("status") != "pass"]
        gates_ok, gate_texts, gate_fails = True, {}, []
        if strict:
            gates_ok, gate_texts, gate_fails = gates_for(s1_8.get(chk, {}), gates, True)
            fails.extend(gate_fails)
        mode = checker_mode(chk, vers)
        cold = [cells[m].get("cold_ms") for m in passed]
        rec = {
            "cnt": len(passed), "tot": tot or float("inf"), "chk": chk, "mode": mode, "gm": gm, "rss": rss,
            "gates_ok": gates_ok, "gate_texts": gate_texts, "fails": fails,
            "cold_sum": round(sum(cold), 2) if cold and all(c is not None for c in cold) else None,
        }
        if is_oracle(chk, mode):
            out["oracle"] = rec
        elif is_warm(chk, mode):
            out["warm"].append(rec)
        elif len(passed) == len(SUITE2_MODELS) and gates_ok:
            out["qual"].append(rec)
        else:
            out["disq"].append(rec)
    out["qual"].sort(key=lambda r: r["tot"])
    out["warm"].sort(key=lambda r: (-r["cnt"], r["tot"]))
    out["disq"].sort(key=lambda r: (-r["cnt"], r["tot"]))
    return out


def fuzztla_annotation(chk: str) -> str:
    return FUZZTLA_CONFORMANCE.get(chk, "—")


def load_history() -> list[dict]:
    if not HISTORY_JSONL.exists():
        return []
    rows = []
    for line in HISTORY_JSONL.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def save_history(entries: list[dict]) -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_JSONL.write_text("".join(json.dumps(e) + "\n" for e in entries))


def write_tsv(entries: list[dict]) -> None:
    cols = [
        "timestamp_utc",
        "git_sha",
        "dirty",
        "tag",
        "profile",
        "host_cpu",
        "vcpus",
        "s1_8w_ms",
        "s1_1w_ms",
        "s2_pass",
        "s2_8w_ms",
        "s2_vs_base_x",
        "s2_geomean_tlc",
        "s2_imm_rank",
        "s2_rss_mb",
        "rival_tla_next_ms",
        "rival_manyan_ms",
        "rival_everystate_ms",
        "rival_fasttlc_ms",
        "m_mcbinary_ms",
        "m_mcbtree_ms",
        "m_fastpaxos_ms",
        "m_cf1s_ms",
        "m_sailfish_ms",
        "notes",
    ]
    base_s2 = entries[0]["summary"]["suite2_8w_total_ms"] if entries else None

    def fmt(v, nd=1):
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.{nd}f}"
        return str(v)

    lines = ["\t".join(cols)]
    for e in entries:
        s = e["summary"]
        hw = e.get("hardware", {})
        riv = s.get("rivals_suite2_8w_ms", {})
        tm = s.get("tiger_suite2_models_ms", {})
        s2 = s.get("suite2_8w_total_ms")
        vs_base = (base_s2 / s2) if (base_s2 and s2 and s2 > 0) else None
        rank_s = f"{s['suite2_immediate_rank']}/{s['suite2_immediate_total']}" if s.get("suite2_immediate_rank") else "-"
        row = [
            e["timestamp_utc"],
            e["git_sha"],
            "dirty" if e.get("git_dirty") else "clean",
            e["tag"],
            e.get("profile", "-"),
            hw.get("cpu_model", "-"),
            str(hw.get("vcpus", "-")),
            fmt(s.get("suite1_8w_total_ms")),
            fmt(s.get("suite1_1w_total_ms")),
            f"{s.get('suite2_8w_pass', 0)}/12",
            fmt(s2),
            f"{vs_base:.2f}x" if vs_base else "-",
            f"{s['suite2_geomean_vs_tlc']:.2f}x" if s.get("suite2_geomean_vs_tlc") else "-",
            rank_s,
            fmt(s.get("suite2_8w_peak_rss_mb")),
            fmt(riv.get("tla-next")),
            fmt(riv.get("manyan")),
            fmt(riv.get("everystate")),
            fmt(riv.get("fasttlc")),
            fmt(tm.get("MCBinarySearch")),
            fmt(tm.get("MCbtree")),
            fmt(tm.get("FastPaxos")),
            fmt(tm.get("cf1s_folklore")),
            fmt(tm.get("TLCSailfish1")),
            e.get("notes", "").replace("\t", " ").replace("\n", " "),
        ]
        lines.append("\t".join(row))
    HISTORY_TSV.write_text("\n".join(lines) + "\n")


def write_progression_md(entries: list[dict]) -> None:
    if not entries:
        return
    base_s2 = entries[0]["summary"]["suite2_8w_total_ms"]
    latest = entries[-1]
    hw = latest.get("hardware", {})
    lines = [
        "# tiger-tla CPU Benchmark Progression Log",
        "",
        "Same-machine Linux `AMD EPYC` (8 vCPU, 16 GB RAM) **CPU-only** progression log on fresh Boat `large` sandboxes (`boat new --type large`).",
        "GPU benchmarks are tracked separately in [`bench/GPU_PROGRESSION.md`](GPU_PROGRESSION.md) (`bench/gpu_bench.py`) and are never mixed with CPU tables.",
        "",
        "**Methodology & Correctness Qualification Gate:**",
        "- Every entry records median-of-3 interleaved wall-clock timings and peak RSS (`/usr/bin/time -f %M`).",
        "- **Buckets are strictly separated:** Immediate CPU (Bucket 1A/1B), Warm / AOT-Compiled CPU (Bucket 2A), GPU (Bucket 3, separate log), Symbolic/Reductions (Bucket 4), and Non-TLA+ Frontends (Bucket 5).",
        "- **Qualification Gate:** Non-oracle checkers must achieve 100% distinct-state/verdict parity with `Java TLC v1.8.0` on every model in the suite (and pass the `Store` bug gate in Bucket 1A) to enter the ranked leaderboard. Checkers that fail any model or bug gate are excluded from rankings and denoted in the **Did Not Qualify** table. `Java TLC v1.8.0` is pinned separately as the **Reference Oracle**.",
        "- **Expanded Bug Gates (all buckets):** runs that record them also require `DeadlockGate` (`rc=11`, catches a silent `-deadlock` default) and `LivenessGate` (`rc=13`, catches silently skipped `PROPERTIES`) alongside `Store` (`rc=12`), in Buckets 1A, 1B and 2A. Runs 1–16 predate these gates and keep their original Store-only Bucket 1A gate.",
        "",
        "## Progression History (Bucket 1: Immediate CPU)",
        "",
        "| Run | Commit | Tag | Suite 1 (8w) | Suite 1 (1w) | Suite 2 (8w) | vs Baseline | Imm. Rank | Peak RSS | `tla-next` (same VM) | Notes |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for i, e in enumerate(entries, 1):
        s = e["summary"]
        s2 = s.get("suite2_8w_total_ms")
        vs_base = f"{base_s2 / s2:.2f}×" if (base_s2 and s2 and s2 > 0) else "—"
        rank = f"#{s['suite2_immediate_rank']}/{s['suite2_immediate_total']}" if s.get("suite2_immediate_rank") else "—"
        sha = f"`{e['git_sha']}`" + ("*" if e.get("git_dirty") else "")
        s1_8 = f"{s['suite1_8w_total_ms']:.1f} ms" if s.get("suite1_8w_total_ms") is not None else "—"
        s1_1 = f"{s['suite1_1w_total_ms']:.1f} ms" if s.get("suite1_1w_total_ms") is not None else "—"
        s2_s = f"**{s2:.1f} ms** ({s['suite2_8w_pass']}/12)" if s2 is not None else "—"
        rss = f"{s['suite2_8w_peak_rss_mb']:.1f} MB" if s.get("suite2_8w_peak_rss_mb") is not None else "—"
        tn = s.get("rivals_suite2_8w_ms", {}).get("tla-next")
        tn_s = f"{tn:.1f} ms" if tn is not None else "—"
        lines.append(
            f"| {i} ({e['timestamp_utc'][:10]}) | {sha} | `{e['tag']}` | {s1_8} | {s1_1} | {s2_s} | {vs_base} | {rank} | {rss} | {tn_s} | {e.get('notes', '')} |"
        )

    lines.extend(["", "## Per-Model `tiger-tla` Suite 2 Progression (8w, ms)", ""])
    hdr = "| Model | " + " | ".join(f"`{e['tag']}`" for e in entries) + " | Baseline → Latest |"
    sep = "|---|" + "|".join("---:" for _ in entries) + "|---:|"
    lines.extend([hdr, sep])
    for m in SUITE2_MODELS:
        vals = []
        for e in entries:
            v = e["summary"].get("tiger_suite2_models_ms", {}).get(m)
            vals.append(f"{v:.1f}" if v is not None else "—")
        v0 = entries[0]["summary"].get("tiger_suite2_models_ms", {}).get(m)
        vn = entries[-1]["summary"].get("tiger_suite2_models_ms", {}).get(m)
        sp = f"{v0 / vn:.2f}×" if (v0 and vn and vn > 0) else "—"
        lines.append(f"| `{m}` | " + " | ".join(vals) + f" | **{sp}** |")

    # Latest same-machine head-to-head table from raw artifact
    raw_path = REPO_ROOT / latest["raw_file"]
    if raw_path.exists():
        raw = json.loads(raw_path.read_text())
        s2 = raw.get("suite2_8w", {})
        s1_8 = raw.get("suite1_8w", {})
        tlc_cells = s2.get("java-tlc", {})
        if not tlc_cells and BASELINE_2026_12_04.exists():
            tlc_cells = json.loads(BASELINE_2026_12_04.read_text()).get("suite2_8w", {}).get("java-tlc", {})

        lines.extend([
            "",
            f"## Latest Same-Machine CPU Leaderboards (`{latest['tag']}` · {latest['timestamp_utc']})",
            "",
            f"- **Host:** `{hw.get('cpu_model', '?')}` · `{hw.get('vcpus', '?')} vCPU` · `{hw.get('ram_mb', '?')} MiB RAM` · `{hw.get('uname', '?')}`",
            f"- **Raw artifact:** `{latest['raw_file']}`",
        ])

        vers = raw.get("versions", {})
        gates, strict = run_gate_models(raw)
        c2 = classify_suite2(s2, s1_8, vers, tlc_cells, gates, strict)
        c1 = classify_suite1(s1_8, vers, gates, strict)
        gate_hdr = " | ".join(f"`{g}`" for g in gates)
        gate_sep = "|".join("---" for _ in gates)

        lines.extend([
            "",
            "### Bucket 1B · Immediate CPU — Real-World Throughput (`tlaplus/Examples`, 12 Models, 8 Workers)",
            "",
            "Cold-start, zero-cache runs on unmodified `.tla` + `.cfg`. Only checkers passing **12/12** exact Java TLC parity are ranked."
            + (f" This run also enforces all {len(gates)} bug gates ({', '.join(f'`{g}`' for g in gates)}, from Bucket 1A)." if strict else ""),
            "",
            "| Rank | Checker | Passed | Total (ms) | Geomean vs TLC | Peak RAM (MB) | Notes |",
            "|---:|---|---:|---:|---:|---:|---|",
        ])
        exact_note = f"all exact + {len(gates)}/{len(gates)} bug gates" if strict else "all exact"
        for rank_i, r in enumerate(c2["qual"], 1):
            gm_s = f"{r['gm']:.2f}×" if r["gm"] else "—"
            rss_s = f"{r['rss']:.1f}" if r["rss"] is not None else "—"
            bold = "**" if r["chk"] == "tiger-tla" else ""
            lines.append(f"| {rank_i} | {bold}`{r['chk']}`{bold} | {r['cnt']}/12 | {bold}{r['tot']:.1f}{bold} | {gm_s} | {rss_s} | {exact_note} |")
        if c2["oracle"] is not None:
            r = c2["oracle"]
            tot_s = f"{r['tot']:.1f}" if r["cnt"] == 12 else f"{r['tot']:.1f}*"
            rss_s = f"{r['rss']:.1f}" if r["rss"] is not None else "—"
            note_s = "reference oracle" if not r["fails"] else "reference oracle (" + ", ".join(r["fails"][:3]) + ")"
            lines.append(f"| oracle | `{r['chk']}` | {r['cnt']}/12 | {tot_s} | 1.00× | {rss_s} | {note_s} |")

        if c2["disq"]:
            lines.extend([
                "",
                "**Did Not Qualify — Bucket 1B (Failed Correctness / Completeness Gate):**",
                "",
                "| Checker | Passed | Failure Reason |",
                "|---|---:|---|",
            ])
            for r in c2["disq"]:
                fails = r["fails"]
                if strict:
                    reason = ", ".join(fails)
                else:
                    reason = ", ".join(fails[:4]) + (f" (+{len(fails)-4} more)" if len(fails) > 4 else "")
                lines.append(f"| `{r['chk']}` | {r['cnt']}/12 | {reason} |")

        if strict:
            lines.extend([
                "",
                f"### Bucket 1A · Immediate CPU — Quick / Startup (5 Models + {len(gates)} Bug Gates, 8 Workers)",
                "",
                "Cold-start latency on small exhaustive specs. Must pass **5/5** exact parity **and** every bug gate to qualify: "
                + ", ".join(f"`{n}` ({what}, `rc={rc}`)" for n, rc, _st, what in BUG_GATES if n in gates) + ".",
                "",
                f"| Rank | Checker | Passed | Total (ms) | Peak RAM (MB) | {gate_hdr} |",
                f"|---:|---|---:|---:|---:|{gate_sep}|",
            ])
        else:
            lines.extend([
                "",
                "### Bucket 1A · Immediate CPU — Quick / Startup (5 Models + `Store` Bug Gate, 8 Workers)",
                "",
                "Cold-start latency on small exhaustive specs. Must pass **5/5** exact parity **and** catch the `Store` safety bug (`rc=12`) to qualify.",
                "",
                "| Rank | Checker | Passed | Total (ms) | Peak RAM (MB) | `Store` Bug Gate |",
                "|---:|---|---:|---:|---:|---|",
            ])

        def gate_cols(r: dict) -> str:
            return " | ".join(r["gate_texts"].get(g, "—") for g in gates)

        for rank_i, r in enumerate(c1["qual"], 1):
            rss_s = f"{r['rss']:.1f}" if r["rss"] is not None else "—"
            bold = "**" if r["chk"] == "tiger-tla" else ""
            lines.append(f"| {rank_i} | {bold}`{r['chk']}`{bold} | {r['cnt']}/5 | {bold}{r['tot']:.1f}{bold} | {rss_s} | {gate_cols(r)} |")
        if c1["oracle"] is not None:
            r = c1["oracle"]
            rss_s = f"{r['rss']:.1f}" if r["rss"] is not None else "—"
            lines.append(f"| oracle | `{r['chk']}` | {r['cnt']}/5 | {r['tot']:.1f} | {rss_s} | {gate_cols(r)} |")

        if c1["disq"]:
            if strict:
                lines.extend([
                    "",
                    "**Did Not Qualify — Bucket 1A (Failed Correctness / Bug Gate):**",
                    "",
                    f"| Checker | Passed | {gate_hdr} | Failure Reason |",
                    f"|---|---:|{gate_sep}|---|",
                ])
            else:
                lines.extend([
                    "",
                    "**Did Not Qualify — Bucket 1A (Failed Correctness / Bug Gate):**",
                    "",
                    "| Checker | Passed | `Store` Bug Gate | Failure Reason |",
                    "|---|---:|---|---|",
                ])
            for r in c1["disq"]:
                lines.append(f"| `{r['chk']}` | {r['cnt']}/5 | {gate_cols(r)} | {', '.join(r['fails'])} |")

        if c2["warm"] or c1["warm"]:
            lines.extend([
                "",
                "### Bucket 2A · Warm / AOT-Compiled CPU (Pre-Compiled Spec Cache, 8 Workers)",
                "",
                "Execution time **after** an ahead-of-time compile/cache warmup step (excluded from Bucket 1 immediate rankings). Cold compile cost is shown beside warm run time.",
            ])
            if any(r["chk"] == "tiger-tla-aot" for r in c1["warm"] + c2["warm"]):
                lines.append(
                    "`tiger-tla-aot`: Cold = `ttla --aot --no-aot-cache`; Warm = `ttla --aot` against a fresh per-model cache primed by one populate pass. Every run is a new process with an empty visited set."
                )
            if strict:
                lines.append(f"Strict run: a warm checker that misses any of the {len(gates)} bug gates is marked **DNQ**.")
            lines.extend([
                "",
                "| Checker | Suite | Passed | Warm Run (ms) | Cold Compile + Run (ms) | Peak RAM (MB) | Notes |",
                "|---|---|---:|---:|---:|---:|---|",
            ])

            def dnq_prefix(r: dict) -> str:
                return "" if r["gates_ok"] else "**DNQ** — " + ", ".join(f for f in r["fails"] if f.split(":")[0] in gates) + "; "

            # Bucket 2A also needs each warm checker's gate verdicts in strict runs.
            c1_by_chk = {r["chk"]: r for r in c1["warm"]}
            cold_s2_map = {r["chk"]: (r["cnt"], r["tot"], r["fails"]) for r in c2["disq"] + c2["qual"]}
            for r in c2["warm"]:
                c_info = cold_s2_map.get(r["chk"].replace("-warm", "-cold"))
                cold_s = "—"
                if c_info is not None:
                    c_cnt, c_tot, c_fails = c_info
                    cold_s = f"{c_tot:.1f}" if c_cnt == 12 else f"{c_tot:.1f}* ({c_cnt}/12: {', '.join(c_fails[:2])})"
                elif r["cold_sum"] is not None and r["cnt"] == 12:
                    cold_s = f"{r['cold_sum']:.1f}"
                rss_s = f"{r['rss']:.1f}" if r["rss"] is not None else "—"
                s2_fails = [f for f in r["fails"] if f.split(":")[0] in SUITE2_MODELS]
                note_s = "all exact (warm cache)" if not s2_fails else ", ".join(s2_fails[:3])
                if strict:
                    gr = c1_by_chk.get(r["chk"])
                    note_s = (dnq_prefix(gr) if gr is not None else "**DNQ** — bug gates not run; ") + note_s
                lines.append(f"| `{r['chk']}` | Examples (12) | {r['cnt']}/12 | {r['tot']:.1f} | {cold_s} | {rss_s} | {note_s} |")
            cold_s1_map = {r["chk"]: (r["cnt"], r["tot"], r["fails"]) for r in c1["disq"] + c1["qual"]}
            for r in c1["warm"]:
                c_info = cold_s1_map.get(r["chk"].replace("-warm", "-cold"))
                if c_info is not None:
                    cold_s = f"{c_info[1]:.1f}" if c_info[0] == 5 else "—"
                else:
                    cold_s = f"{r['cold_sum']:.1f}" if (r["cold_sum"] is not None and r["cnt"] == 5) else "—"
                rss_s = f"{r['rss']:.1f}" if r["rss"] is not None else "—"
                if strict:
                    gates_s = ", ".join(f"{g} {r['gate_texts'].get(g, '—')}" for g in gates)
                    note_s = f"{dnq_prefix(r)}Gates: {gates_s}"
                else:
                    note_s = f"Store: {r['store_s']}"
                lines.append(f"| `{r['chk']}` | Quick (5) | {r['cnt']}/5 | {r['tot']:.1f} | {cold_s} | {rss_s} | {note_s} |")

        if raw.get("suite3_spock"):
            spock_pass = sum(1 for sc in raw["suite3_spock"].values() if sc.get("status") == "pass")
            spock_tot = len(raw["suite3_spock"])
            lines.extend([
                "",
                "### Bucket 5 · Non-TLA+ / Alternative Frontends (Paired vs `spock`, `.spock` vs `.tla`, 8 Workers)",
                "",
                f"Non-drop-in syntax paired against `tiger-tla` (`--no-cache`). `spock` passed **{spock_pass}/{spock_tot}** models (did not qualify for drop-in TLA+ buckets).",
                "",
                "| Model | `tiger-tla` (.tla) | `spock` (.spock) | Ratio (`spock/tiger`) |",
                "|---|---:|---:|---:|",
            ])
            for m, sc in raw["suite3_spock"].items():
                tc = s1_8.get("tiger-tla", {}).get("GameOfLife", {}) if m == "GameOfLife" else s2.get("tiger-tla", {}).get(m, {})
                tms = f"{tc['ms']:.1f} ms" if tc.get("status") == "pass" else "FAIL"
                sms = f"{sc['ms']:.1f} ms" if sc.get("status") == "pass" else sc.get("status", "FAIL")
                ratio = f"{sc['ms']/tc['ms']:.2f}×" if (tc.get("status") == "pass" and sc.get("status") == "pass" and tc.get("ms")) else "—"
                lines.append(f"| `{m}` | {tms} | {sms} | {ratio} |")

        # Informational only: never affects ranking or qualification.
        seen = []
        for suite in (s2, s1_8):
            for chk in suite:
                if chk not in seen:
                    seen.append(chk)
        seen.sort(key=lambda c: (c != "tiger-tla", c != "java-tlc", c))
        lines.extend([
            "",
            "### FuzzTLA Differential Conformance (Informational)",
            "",
            "Known differential-testing results per checker in this run, from `tlaplus/model-checker-hardening` (FuzzTLA) campaigns and Konnov, "
            f"*Who Checks the Model Checkers: Hardened Testing of TLA+ Tools*, {FUZZTLA_PAPER}. Verified facts only; `—` means no published result was verified. Does not affect qualification.",
            "",
            "| Checker | FuzzTLA Conformance |",
            "|---|---|",
        ])
        for chk in seen:
            lines.append(f"| `{chk}` | {fuzztla_annotation(chk)} |")

    lines.extend([
        "",
        "## Separate GPU Benchmarks",
        "",
        "GPU explicit-state BFS benchmarks (Bucket 3: Apple Silicon Metal / future CUDA & ROCm) are tracked separately in [`bench/GPU_PROGRESSION.md`](GPU_PROGRESSION.md) via `python3 bench/gpu_bench.py`.",
        "",
        "## Running the Next Autoresearch Measurement",
        "",
        "```sh",
        "# Full same-machine comparison on a fresh 8-vCPU Boat VM (auto-deletes VM on completion):",
        'python3 bench/boat_autoresearch.py --tag "<exp-name>" --profile core --notes "<what changed>"',
        "",
        "# Fast inner loop (tiger-tla + tla-next live anchor on a fresh Boat VM):",
        'python3 bench/boat_autoresearch.py --tag "<exp-name>" --profile anchor --notes "<what changed>"',
        "```",
        "",
        "Symbolic / IC3 (Bucket 4A), certified reductions (Bucket 4B) and incremental `--cache` (Bucket 2B) are tracked separately in [`bench/SYMBOLIC_PROGRESSION.md`](SYMBOLIC_PROGRESSION.md) via `python3 bench/symbolic_bench.py`.",
        "",
    ])
    PROGRESSION_MD.write_text("\n".join(lines))


def seed_baseline() -> None:
    entries = load_history()
    if any(e.get("tag") == "v0.4.0-baseline" for e in entries):
        print("Baseline v0.4.0-baseline already in bench/history.jsonl")
        write_tsv(entries)
        write_progression_md(entries)
        return
    if not BASELINE_2026_12_04.exists():
        raise FileNotFoundError(f"Missing baseline file {BASELINE_2026_12_04}")
    raw = json.loads(BASELINE_2026_12_04.read_text())
    entry = {
        "run_id": "2026-12-04T00:00:00Z_v0.4.0-baseline",
        "timestamp_utc": "2026-12-04T00:00:00Z",
        "tag": "v0.4.0-baseline",
        "notes": "22-checker Boat baseline (tiger-tla v0.4.0)",
        "git_sha": raw.get("versions", {}).get("tiger-tla", {}).get("sha", "8bd72b6"),
        "git_dirty": False,
        "profile": "full-22",
        "boat_snapshot": None,
        "hardware": raw.get("hardware", {}),
        "raw_file": "bench/results_2026-12-04.json",
        "summary": summarize_raw(raw),
    }
    entries.insert(0, entry)
    save_history(entries)
    write_tsv(entries)
    write_progression_md(entries)
    print(f"Seeded v0.4.0-baseline into {HISTORY_JSONL}, {HISTORY_TSV}, {PROGRESSION_MD}")


def pack_source_tarball(out_tar: Path) -> None:
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in PACK_INCLUDE_PATHS:
            p = REPO_ROOT / rel
            if not p.exists():
                continue
            tf.add(
                p,
                arcname=rel,
                filter=lambda ti: None if (".zig-cache" in ti.name or "/._" in ti.name or Path(ti.name).name.startswith("._")) else ti,
            )


def create_boat_sandbox(name: str) -> str:
    p = sh(["boat", "new", "--type", "large", "--ttl", "7200", "--name", name, "--json"])
    sandbox_id = None
    for line in p.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        ev = json.loads(line)
        if ev.get("id"):
            sandbox_id = ev["id"]
    if not sandbox_id:
        raise RuntimeError(f"Failed to parse sandbox id from boat new output:\n{p.stdout}\n{p.stderr}")
    return sandbox_id


def bootstrap_fresh_sandbox(sandbox_id: str, rivals_cache: Path, need_java: bool) -> None:
    print(f"Bootstrapping Zig 0.16.0 + tools on {sandbox_id}...", flush=True)
    extra_pkg = "openjdk-21-jre-headless" if need_java else ""
    boot_script = f"""
set -euo pipefail
mkdir -p /home/user/bench_work/bin /home/user/.local/bin
sudo apt-get update -qq
sudo apt-get install -y -qq time lld xz-utils curl gcc {extra_pkg} >/dev/null
if [ ! -x /home/user/.local/zig-x86_64-linux-0.16.0/zig ]; then
  curl -fsSL {ZIG_LINUX_URL} | tar -xJ -C /home/user/.local
fi
ln -sf /home/user/.local/zig-x86_64-linux-0.16.0/zig /home/user/.local/bin/zig
/home/user/.local/bin/zig version
"""
    bp = subprocess.run(["boat", "exec", "--timeout", "0", sandbox_id, "--", "bash", "-lc", boot_script], text=True)
    if bp.returncode != 0:
        raise RuntimeError(f"Bootstrap failed on {sandbox_id}")
    if rivals_cache.exists():
        print(f"Uploading cached Linux rivals ({rivals_cache.stat().st_size / (1024 * 1024):.1f} MiB)...", flush=True)
        sh(["boat", "scp", str(rivals_cache), f"{sandbox_id}:/home/user/rivals-x86_64-linux.tar.gz"])
        sh(["boat", "exec", "--timeout", "120", sandbox_id, "--", "bash", "-lc",
            "tar -xzf /home/user/rivals-x86_64-linux.tar.gz -C /home/user/bench_work && chmod +x /home/user/bench_work/bin/*"])
    else:
        print(f"Note: rivals cache not found at {rivals_cache}; only tiger-tla will run unless --sandbox has rivals.", flush=True)


def run_boat_bench(args) -> None:
    seed_baseline()
    sha, dirty = git_info()
    now_utc = dt.datetime.now(dt.timezone.utc)
    ts_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_file = now_utc.strftime("%Y-%m-%d_%H%M%S")
    safe_tag = re.sub(r"[^a-zA-Z0-9._-]+", "-", args.tag).strip("-") or "run"

    created_here = False
    sandbox_id = args.sandbox
    if not sandbox_id:
        print("Creating fresh large (8-vCPU) Boat sandbox...", flush=True)
        sandbox_id = create_boat_sandbox(f"tiger-bench-{safe_tag}")
        created_here = True
        print(f"Ready sandbox: {sandbox_id}", flush=True)
        bootstrap_fresh_sandbox(sandbox_id, Path(args.rivals_cache), need_java=(args.profile == "full"))

    try:
        with tempfile.TemporaryDirectory(prefix="boat_pack_") as td:
            td_p = Path(td)
            src_tar = td_p / "zig_tla_src.tar.gz"
            runner_file = td_p / "remote_runner.py"
            print("Packing local zig-tla source (including uncommitted working tree edits)...", flush=True)
            pack_source_tarball(src_tar)
            runner_file.write_text(REMOTE_RUNNER_PY)

            print(f"Uploading source ({src_tar.stat().st_size / 1024:.0f} KiB) and runner to {sandbox_id}...", flush=True)
            sh(["boat", "scp", str(src_tar), f"{sandbox_id}:/home/user/zig_tla_src.tar.gz"])
            sh(["boat", "scp", str(runner_file), f"{sandbox_id}:/home/user/bench_work/remote_runner.py"])

            print(f"Building tiger-tla (ReleaseSafe) natively on {sandbox_id}...", flush=True)
            build_script = """
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
mkdir -p /home/user/zig-tla /home/user/bench_work/bin /home/user/bench_work/examples
rm -rf /home/user/zig-tla/src /home/user/zig-tla/include /home/user/zig-tla/tools /home/user/zig-tla/examples
tar -xzf /home/user/zig_tla_src.tar.gz -C /home/user/zig-tla
rm -rf /home/user/bench_work/examples
cp -a /home/user/zig-tla/examples /home/user/bench_work/examples
cd /home/user/zig-tla
zig build
cp zig-out/bin/ttla /home/user/bench_work/bin/tiger-tla
chmod +x /home/user/bench_work/bin/tiger-tla
ls -lh /home/user/bench_work/bin/tiger-tla
"""
            bp = subprocess.run(
                ["boat", "exec", "--timeout", "0", sandbox_id, "--", "bash", "-lc", build_script],
                text=True,
            )
            if bp.returncode != 0:
                raise RuntimeError(f"Remote zig build failed with exit code {bp.returncode}")

            focus_flag = "--focus-1w" if args.focus_1w else ""
            print(f"Running Boat benchmark (profile={args.profile}, rounds={args.rounds})...", flush=True)
            run_cmd = (
                f"python3 /home/user/bench_work/remote_runner.py "
                f"--profile {args.profile} --rounds {args.rounds} {focus_flag} "
                f"--out /home/user/bench_work/run_result.json"
            )
            rp = subprocess.run(
                ["boat", "exec", "--timeout", "0", sandbox_id, "--", "bash", "-lc", run_cmd],
                text=True,
            )
            if rp.returncode != 0:
                raise RuntimeError(f"Remote benchmark failed with exit code {rp.returncode}")

            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            raw_dest = RUNS_DIR / f"{ts_file}_{safe_tag}.json"
            sh(["boat", "scp", f"{sandbox_id}:/home/user/bench_work/run_result.json", str(raw_dest)])
            raw = json.loads(raw_dest.read_text())
            raw["meta"] = {
                "timestamp_utc": ts_iso,
                "tag": args.tag,
                "notes": args.notes,
                "git_sha": sha,
                "git_dirty": dirty,
                "boat_sandbox": sandbox_id,
            }
            raw_dest.write_text(json.dumps(raw, indent=2) + "\n")

            tlc_fb = None
            if BASELINE_2026_12_04.exists():
                tlc_fb = json.loads(BASELINE_2026_12_04.read_text()).get("suite2_8w", {}).get("java-tlc")

            entry = {
                "run_id": f"{ts_iso}_{safe_tag}",
                "timestamp_utc": ts_iso,
                "tag": args.tag,
                "notes": args.notes,
                "git_sha": sha,
                "git_dirty": dirty,
                "profile": args.profile,
                "hardware": raw.get("hardware", {}),
                "raw_file": str(raw_dest.relative_to(REPO_ROOT)),
                "summary": summarize_raw(raw, tlc_fallback=tlc_fb),
            }
            entries = load_history()
            entries.append(entry)
            save_history(entries)
            write_tsv(entries)
            write_progression_md(entries)
            print(f"\nLogged run -> {raw_dest}", flush=True)
            print(f"Updated -> {HISTORY_JSONL}, {HISTORY_TSV}, {PROGRESSION_MD}", flush=True)
    finally:
        if created_here and not args.keep_sandbox:
            print(f"Deleting Boat sandbox {sandbox_id}...", flush=True)
            subprocess.run(["boat", "delete", "--yes", sandbox_id], check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Boat 8-vCPU autoresearch benchmark runner & progression logger")
    ap.add_argument("--seed-baseline", action="store_true", help="Import 2026-12-04 baseline into history logs")
    ap.add_argument("--rebuild-views", action="store_true", help="Regenerate history.tsv & PROGRESSION.md from history.jsonl")
    ap.add_argument("--tag", default="", help="Short label for this run (e.g. wave12-imm-exec)")
    ap.add_argument("--notes", default="", help="One-line description of what changed")
    ap.add_argument("--profile", choices=["tiger-only", "anchor", "core", "rivals", "full"], default="core")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--focus-1w", action="store_true", help="Also run 1-worker tiger-tla focus specs")
    ap.add_argument("--rivals-cache", default=str(DEFAULT_RIVALS_CACHE), help="Local cached Linux x86_64 rivals tarball")
    ap.add_argument("--sandbox", default="", help="Reuse an existing running Boat sandbox id instead of creating a new one")
    ap.add_argument("--keep-sandbox", action="store_true", help="Keep newly created Boat sandbox after run")
    args = ap.parse_args()

    if args.seed_baseline:
        seed_baseline()
        return
    if args.rebuild_views:
        entries = load_history()
        write_tsv(entries)
        write_progression_md(entries)
        print(f"Rebuilt {HISTORY_TSV} and {PROGRESSION_MD} ({len(entries)} entries)")
        return
    if not args.tag:
        ap.error("--tag is required when running a Boat benchmark")
    run_boat_bench(args)


if __name__ == "__main__":
    main()
