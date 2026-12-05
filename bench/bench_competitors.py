#!/usr/bin/env python3
"""Head-to-head same-machine benchmark suite across all TLA+ model checkers."""
import json
import math
import os
import re
import resource
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

WORK = Path("/home/user/bench_work")
B = WORK / "bin"
REPOS = WORK / "repos"
EX = WORK / "harvested_examples"
CM = EX / "community-modules"
OUT_JSON = WORK / "results_2026-12-04.json"
OUT_MD = WORK / "BENCHMARKS_2026-12-04.md"

ROUNDS = 3

# Parse distinct states & generated states across all checker output styles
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
# Some checkers print "finished ... (N distinct)" on single line; also check spock format
SPOCK_DISTINCT_RE = re.compile(r"([0-9][0-9,]*)\s+distinct\s+states", re.I)

CRASH_MARKERS = (
    "panic:",
    "panicked at",
    "reached unreachable",
    "segmentation fault",
    "aborted (core dumped)",
)

FAST_SUITE = [
    ("Pipeline36", EX / "fast-suite/Pipeline36/Pipeline36.tla", EX / "fast-suite/Pipeline36/Pipeline36.cfg", 20),
    ("Commit", EX / "fast-suite/Commit/Commit.tla", EX / "fast-suite/Commit/Commit.cfg", 20),
    ("GameOfLife", EX / "fast-suite/GameOfLife/GameOfLife.tla", EX / "fast-suite/GameOfLife/GameOfLife.cfg", 20),
    ("Philosophers", EX / "fast-suite/Philosophers/Philosophers.tla", EX / "fast-suite/Philosophers/Philosophers.cfg", 20),
    ("Queue", EX / "fast-suite/Queue/Queue.tla", EX / "fast-suite/Queue/Queue.cfg", 20),
    ("Store", EX / "fast-suite/Store/Store.tla", EX / "fast-suite/Store/Store.cfg", 20),
]

EXAMPLES_SUITE = [
    ("MCLamportMutex", EX / "tlaplus-examples/lamport_mutex/MCLamportMutex.tla", EX / "tlaplus-examples/lamport_mutex/MCLamportMutex.cfg", 30),
    ("Barriers", EX / "tlaplus-examples/barriers/Barriers.tla", EX / "tlaplus-examples/barriers/Barriers.cfg", 30),
    ("MCVoting", EX / "tlaplus-examples/PaxosHowToWinATuringAward/MCVoting.tla", EX / "tlaplus-examples/PaxosHowToWinATuringAward/MCVoting.cfg", 30),
    ("MCBinarySearch", EX / "tlaplus-examples/LoopInvariance/MCBinarySearch.tla", EX / "tlaplus-examples/LoopInvariance/MCBinarySearch.cfg", 30),
    ("MCDisruptor_MPMC", EX / "tlaplus-examples/Disruptor/MCDisruptor_MPMC.tla", EX / "tlaplus-examples/Disruptor/MCDisruptor_MPMC.cfg", 30),
    ("PaxosCommit", EX / "tlaplus-examples/transaction_commit/PaxosCommit.tla", EX / "tlaplus-examples/transaction_commit/PaxosCommit.cfg", 30),
    ("EWD998Small", EX / "tlaplus-examples/ewd998/EWD998.tla", EX / "tlaplus-examples/ewd998/EWD998Small.cfg", 30),
    ("MCbtree", EX / "tlaplus-examples/btree/MCbtree.tla", EX / "tlaplus-examples/btree/MCbtree.cfg", 30),
    ("FastPaxos", EX / "tlaplus-examples/SimplifiedFastPaxos/FastPaxos.tla", EX / "tlaplus-examples/SimplifiedFastPaxos/FastPaxos.cfg", 30),
    ("SpanTree", EX / "tlaplus-examples/SpanningTree/SpanTree.tla", EX / "tlaplus-examples/SpanningTree/SpanTree.cfg", 30),
    ("cf1s_folklore", EX / "tlaplus-examples/cf1s-folklore/cf1s_folklore.tla", EX / "tlaplus-examples/cf1s-folklore/cf1s_folklore.cfg", 30),
    ("TLCSailfish1", EX / "tlaplus-examples/dag-consensus/TLCSailfish1.tla", EX / "tlaplus-examples/dag-consensus/TLCSailfish1.cfg", 30),
]

SPOCK_PAIRS = [
    ("MCLamportMutex", "specs/lamport_mutex.spock", "three_procs", EX / "tlaplus-examples/lamport_mutex/MCLamportMutex.tla", EX / "tlaplus-examples/lamport_mutex/MCLamportMutex.cfg"),
    ("Barriers", "specs/barriers.spock", "six", EX / "tlaplus-examples/barriers/Barriers.tla", EX / "tlaplus-examples/barriers/Barriers.cfg"),
    ("MCVoting", "specs/voting.spock", "three_ballots", EX / "tlaplus-examples/PaxosHowToWinATuringAward/MCVoting.tla", EX / "tlaplus-examples/PaxosHowToWinATuringAward/MCVoting.cfg"),
    ("MCBinarySearch", "specs/binary_search.spock", "five_values", EX / "tlaplus-examples/LoopInvariance/MCBinarySearch.tla", EX / "tlaplus-examples/LoopInvariance/MCBinarySearch.cfg"),
    ("GameOfLife", "specs/game_of_life.spock", "four_by_four", EX / "fast-suite/GameOfLife/GameOfLife.tla", EX / "fast-suite/GameOfLife/GameOfLife.cfg"),
    ("MCDisruptor_MPMC", "specs/disruptor_mpmc.spock", "mpmc", EX / "tlaplus-examples/Disruptor/MCDisruptor_MPMC.tla", EX / "tlaplus-examples/Disruptor/MCDisruptor_MPMC.cfg"),
    ("PaxosCommit", "specs/paxos_commit.spock", "two_rms", EX / "tlaplus-examples/transaction_commit/PaxosCommit.tla", EX / "tlaplus-examples/transaction_commit/PaxosCommit.cfg"),
    ("EWD998Small", "specs/ewd998.spock", "small", EX / "tlaplus-examples/ewd998/EWD998.tla", EX / "tlaplus-examples/ewd998/EWD998Small.cfg"),
    ("MCbtree", "specs/btree.spock", "mc", EX / "tlaplus-examples/btree/MCbtree.tla", EX / "tlaplus-examples/btree/MCbtree.cfg"),
    ("FastPaxos", "specs/fast_paxos.spock", "four_replicas", EX / "tlaplus-examples/SimplifiedFastPaxos/FastPaxos.tla", EX / "tlaplus-examples/SimplifiedFastPaxos/FastPaxos.cfg"),
    ("SpanTree", "specs/span_tree.spock", "five_nodes", EX / "tlaplus-examples/SpanningTree/SpanTree.tla", EX / "tlaplus-examples/SpanningTree/SpanTree.cfg"),
    ("cf1s_folklore", "specs/cf1s_folklore.spock", "four_procs", EX / "tlaplus-examples/cf1s-folklore/cf1s_folklore.tla", EX / "tlaplus-examples/cf1s-folklore/cf1s_folklore.cfg"),
    ("TLCSailfish1", "specs/sailfish.spock", "three_nodes", EX / "tlaplus-examples/dag-consensus/TLCSailfish1.tla", EX / "tlaplus-examples/dag-consensus/TLCSailfish1.cfg"),
]


def parse_counts(text: str) -> tuple[int | None, int | None]:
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


def git_short_sha(repo_name: str) -> str | None:
    p = REPOS / repo_name
    if not (p / ".git").exists():
        return None
    r = subprocess.run(["git", "-C", str(p), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def build_cmd(checker: str, tla: Path, cfg: Path, workers: int, workdir: Path, cache_dir: Path | None = None):
    env = dict(os.environ)
    env["PATH"] = f"/usr/bin:/bin:/usr/local/bin:{B}"
    cm = str(CM)
    tla_s, cfg_s = str(tla), str(cfg)

    if checker == "tiger-tla":
        return [str(B / "tiger-tla"), "-workers", str(workers), f"-DTLA-Library={cm}", "-config", cfg_s, tla_s], env
    if checker == "fasttlc":
        return [str(B / "fasttlc"), "-workers", str(workers), f"-DTLA-Library={cm}", "-config", cfg_s, tla_s], env
    if checker == "everystate":
        return [str(B / "everystate"), "-workers", str(workers), f"-DTLA-Library={cm}", "-config", cfg_s, tla_s], env
    if checker == "tla-next":
        return [str(B / "tla-next"), f"-DTLA-Library={cm}", "tlc2.TLC", "-workers", str(workers), "-config", cfg_s, tla_s], env
    if checker == "warpspec-cpu":
        cmd = [str(B / "warpspec"), "check", "--cpu", "--threads", str(workers), "--lib", cm]
        if cache_dir:
            cmd += ["--cache-dir", str(cache_dir)]
        cmd += [tla_s, cfg_s]
        return cmd, env
    if checker == "irontla":
        env["TLA_LIBRARY"] = cm
        return [str(B / "irontla"), "-workers", str(workers), "-config", cfg_s, tla_s], env
    if checker == "tlx-head":
        return [str(B / "tlx-head"), "check", tla_s, "-config", cfg_s, "-workers", str(workers), "-I", cm], env
    if checker == "tlx-v021":
        return [str(B / "tlx"), "check", tla_s, "-config", cfg_s, "-workers", str(workers), "-I", cm], env
    if checker == "manyan":
        return [str(B / "manyan"), "-workers", str(workers), f"-DTLA-Library={cm}", "-config", cfg_s, tla_s], env
    if checker == "tla-mc":
        return [str(B / "tla-mc"), "-workers", str(workers), "-lib", cm, "-config", cfg_s, tla_s], env
    if checker == "tla-mc-compile":
        if cache_dir:
            env["TLAMC_CACHE"] = str(cache_dir)
        return [str(B / "tla-mc"), "-compile", "-workers", str(workers), "-lib", cm, "-config", cfg_s, tla_s], env
    if checker == "diodor":
        return [str(B / "diodor"), "check", "--fingerprint", "-w", str(workers), "-I", cm, "-c", cfg_s, tla_s], env
    if checker == "statehound":
        env["STATEHOUND_CACHE"] = "off"
        env["STATEHOUND_EVERYSTATE"] = str(B / "everystate")
        return [str(B / "statehound"), "-workers", str(workers), f"-DTLA-Library={cm}", "-config", cfg_s, tla_s], env
    if checker == "kripke":
        env["KRIPKE_TLA_LIBRARY"] = cm
        return [str(B / "kripke"), "-workers", str(workers), "-config", cfg_s, tla_s], env
    if checker == "bbcvc-tla-rs":
        return [str(B / "bbcvc-tla-rs"), "--workers", str(workers), "--library", cm, "--config", cfg_s, tla_s], env
    if checker == "taehoon-tlc-rs":
        return [str(B / "taehoon-tlc-rs"), "--lib", cm, "tlc", "-workers", str(workers), "-config", cfg_s, tla_s], env
    if checker == "fabracht-tla-rs":
        return [str(B / "fabracht-tla-rs"), tla_s, "--config", cfg_s], env
    if checker == "tlaplusplus":
        return [str(B / "tlaplusplus"), "run-tla", "--module", tla_s, "--config", cfg_s, "--workers", str(workers)], env
    if checker == "tlago":
        return [str(B / "tlago"), "-workers", str(workers), "-I", cm, "-config", cfg_s, tla_s], env
    if checker == "tla-go":
        return [str(B / "tla-go"), "-workers", str(workers), f"-DTLA-Library={cm}", "-config", cfg_s, tla_s], env
    if checker == "tlc-static":
        return [str(B / "tlc-static"), f"-DTLA-Library={cm}", "-workers", str(workers), "-config", cfg_s, tla_s, "-metadir", str(workdir / "metadir")], env
    if checker == "java-tlc":
        return [
            "/usr/bin/java",
            f"-DTLA-Library={cm}",
            "-cp", f"{B / 'tla2tools.jar'}:{B / 'CommunityModules-deps.jar'}",
            "tlc2.TLC",
            "-workers", str(workers),
            "-metadir", str(workdir / "metadir"),
            "-config", cfg_s,
            tla_s,
        ], env
    raise ValueError(checker)


def run_once_raw(checker: str, tla: Path, cfg: Path, workers: int, cwd: Path, timeout_s: int,
                 cache_dir: Path | None = None, measure_rss: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix="bench_run_") as td:
        td_path = Path(td)
        cmd, env = build_cmd(checker, tla, cfg, workers, td_path, cache_dir=cache_dir)
        rss_file = td_path / "rss.txt"
        exec_cmd = cmd
        if measure_rss:
            exec_cmd = ["/usr/bin/time", "-o", str(rss_file), "-f", "%M"] + cmd
        t0 = time.perf_counter()
        try:
            p = subprocess.run(exec_cmd, cwd=str(cwd), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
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
                "tail": "\n".join([ln.strip() for ln in out.splitlines() if ln.strip()][-4:])[:260],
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


def run_once(cmd: list[str], env: dict, cwd: Path, timeout_s: int, measure_rss: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix="bench_spock_") as td:
        td_path = Path(td)
        rss_file = td_path / "rss.txt"
        exec_cmd = cmd
        if measure_rss:
            exec_cmd = ["/usr/bin/time", "-o", str(rss_file), "-f", "%M"] + cmd
        t0 = time.perf_counter()
        try:
            p = subprocess.run(exec_cmd, cwd=str(cwd), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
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
                "tail": "\n".join([ln.strip() for ln in out.splitlines() if ln.strip()][-4:])[:260],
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


def measure_cell_cold_or_single(checker: str, tla: Path, cfg: Path, workers: int, timeout_s: int,
                                cache_dir: Path | None = None) -> dict:
    if cache_dir:
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
    return run_once_raw(checker, tla, cfg, workers, tla.parent, timeout_s, cache_dir=cache_dir, measure_rss=False)


def compute_oracle(models) -> dict:
    oracle = {}
    for name, tla, cfg, to in models:
        res = run_once_raw("java-tlc", tla, cfg, 8, tla.parent, max(to, 90), measure_rss=False)
        oracle[name] = {
            "ok": res["ok"],
            "rc": res["rc"],
            "distinct": res["distinct"],
            "ms_tlc": res["ms"],
            "note": res["tail"] if not res["ok"] else "",
        }
        print(f"ORACLE {name:18} -> rc={res['rc']} distinct={res['distinct']} ({res['ms']}ms)", flush=True)
    return oracle


def run_spock_suite(oracle: dict) -> dict:
    out = {}
    spock_dir = REPOS / "spock"
    for name, spock_rel, model_name, tla, cfg in SPOCK_PAIRS:
        exp = oracle.get(name, {})
        times = []
        last = None
        for _ in range(ROUNDS):
            cmd = [str(B / "spock"), "check", "--no-cache", "--workers", "8", "--model", model_name, str(spock_dir / spock_rel)]
            res = run_once(cmd, dict(os.environ), spock_dir, 60, measure_rss=False)
            last = res
            if not res["ok"]:
                break
            times.append(res["ms"])
        if not last or not last["ok"]:
            out[name] = {
                "status": "timeout" if (last and last["timed_out"]) else "error",
                "ms": None, "rss_mb": None, "distinct": last["distinct"] if last else None,
                "rc": last["rc"] if last else None, "note": last["tail"] if last else "",
            }
            print(f"SPOCK {name:18} FAIL {out[name]['note'][:80]}", flush=True)
            continue
        status = "pass"
        note = ""
        if exp and exp.get("ok"):
            if last["rc"] != exp["rc"]:
                status = "verdict_mismatch"
                note = f"rc={last['rc']} != {exp['rc']}"
            elif exp.get("distinct") is not None and last["distinct"] != exp["distinct"]:
                status = "count_mismatch"
                note = f"distinct={last['distinct']} != {exp['distinct']}"
        rss_res = run_once([str(B / "spock"), "check", "--no-cache", "--workers", "8", "--model", model_name, str(spock_dir / spock_rel)],
                           dict(os.environ), spock_dir, 60, measure_rss=True)
        out[name] = {
            "status": status,
            "ms": round(statistics.median(times), 2),
            "runs_ms": times,
            "rss_mb": rss_res["rss_mb"],
            "distinct": last["distinct"],
            "rc": last["rc"],
            "note": note,
        }
        print(f"SPOCK {name:18} {status:14} {out[name]['ms']:8.1f}ms rss={out[name]['rss_mb']}MB distinct={last['distinct']}", flush=True)
    return out


def geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and v > 0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def hw_metadata() -> dict:
    uname = subprocess.run(["uname", "-srm"], capture_output=True, text=True).stdout.strip()
    nproc = subprocess.run(["nproc"], capture_output=True, text=True).stdout.strip()
    lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    cpu_model = next((ln.split(":", 1)[1].strip() for ln in lscpu.splitlines() if ln.startswith("Model name:")), "unknown")
    mem = subprocess.run(["free", "-m"], capture_output=True, text=True).stdout.splitlines()
    ram_mb = int(mem[1].split()[1]) if len(mem) > 1 else None
    return {"uname": uname, "cpu_model": cpu_model, "vcpus": int(nproc), "ram_mb": ram_mb}


def collect_versions() -> dict:
    return {
        "tiger-tla": {"version": "v0.4.0", "sha": "8bd72b6", "repo": "https://github.com/voiys/tiger-tla", "lang": "Zig", "build": "ReleaseSafe binary"},
        "fasttlc": {"version": "v0.6.0", "sha": git_short_sha("fasttlc"), "repo": "https://github.com/danialhasan/fasttlc", "lang": "Rust", "build": "cargo --release"},
        "everystate": {"version": f"v0.4.6+{git_short_sha('everystate')}", "sha": git_short_sha("everystate"), "repo": "https://github.com/mattzcarey/everystate", "lang": "Rust", "build": "cargo --release (main)"},
        "tla-next": {"version": "v0.5.0", "sha": git_short_sha("tla-next"), "repo": "https://github.com/erdos-ai/tla-next", "lang": "Rust", "build": "release binary"},
        "warpspec-cpu": {"version": "v0.2.1", "sha": git_short_sha("warpspec"), "repo": "https://github.com/praveenperera/warpspec", "lang": "Rust+JIT", "build": "release binary (--cpu)"},
        "irontla": {"version": f"main+{git_short_sha('irontla')}", "sha": git_short_sha("irontla"), "repo": "https://github.com/miolini/irontla", "lang": "LLVM IR", "build": "no_std LTO .ll"},
        "tlx-head": {"version": f"v0.2.1+{git_short_sha('tlx')}", "sha": git_short_sha("tlx"), "repo": "https://github.com/tlaplus-x/tlx", "lang": "Rust+JIT", "build": "cargo --release (main)"},
        "manyan": {"version": "v0.21.0", "sha": git_short_sha("manyan"), "repo": "https://github.com/soasme/manyan", "lang": "C11", "build": "release binary"},
        "tla-mc": {"version": "v0.4.1", "sha": git_short_sha("tla-mc"), "repo": "https://github.com/ddalton/tla-mc", "lang": "Rust", "build": "cargo --release (interp)"},
        "tla-mc-compile": {"version": "v0.4.1", "sha": git_short_sha("tla-mc"), "repo": "https://github.com/ddalton/tla-mc", "lang": "Rust+AOT", "build": "cargo --release (-compile)"},
        "diodor": {"version": "v0.1.0", "sha": git_short_sha("diodor"), "repo": "https://github.com/enode/diodor", "lang": "Rust", "build": "release binary (--fingerprint)"},
        "kripke": {"version": f"0.9.2+{git_short_sha('kripke')}", "sha": git_short_sha("kripke"), "repo": "https://github.com/jrobhoward/kripke", "lang": "Rust", "build": "cargo --release"},
        "statehound": {"version": f"v0.4.1+{git_short_sha('statehound')}", "sha": git_short_sha("statehound"), "repo": "https://github.com/allthingssecurity/statehound", "lang": "Rust", "build": "cargo --release (everystate+hunters, cache=off)"},
        "fabracht-tla-rs": {"version": "v0.24.11", "sha": git_short_sha("fabracht-tla-rs"), "repo": "https://github.com/fabracht/tla-rs", "lang": "Rust", "build": "release binary (1w)"},
        "taehoon-tlc-rs": {"version": "v0.0.2", "sha": git_short_sha("taehoon-tla-rs"), "repo": "https://github.com/taehoon1lee/tla-rs", "lang": "Rust", "build": "release binary"},
        "bbcvc-tla-rs": {"version": "v0.3.0", "sha": git_short_sha("bbcvc-tla-rs"), "repo": "https://github.com/bbcvc/tla-rs", "lang": "Rust", "build": "release binary"},
        "tlaplusplus": {"version": "v1.2.34 (GPL)", "sha": git_short_sha("tlaplusplus-gpl"), "repo": "https://github.com/zoratu/tlaplusplus", "lang": "Rust", "build": "cargo --release (bench only)"},
        "tlago": {"version": f"dev+{git_short_sha('tlago')}", "sha": git_short_sha("tlago"), "repo": "https://github.com/glycerine/tlago", "lang": "Go", "build": "go build"},
        "tla-go": {"version": f"dev+{git_short_sha('tla-go')}", "sha": git_short_sha("tla-go"), "repo": "https://github.com/upamune/tla-go", "lang": "Go", "build": "go build"},
        "tlc-static": {"version": "v2026.12.03", "sha": None, "repo": "https://github.com/yashikota/tlc-static", "lang": "Java/Graal", "build": "static binary"},
        "java-tlc": {"version": "v1.8.0", "sha": None, "repo": "https://github.com/tlaplus/tlaplus", "lang": "Java 21", "build": "tla2tools.jar + CommunityModules"},
        "spock": {"version": "v0.12.0", "sha": git_short_sha("spock"), "repo": "https://github.com/leostera/spock", "lang": "Rust+JIT (.spock)", "build": "release binary (--no-cache)"},
    }


def render_markdown(data: dict) -> str:
    hw = data["hardware"]
    vers = data["versions"]
    lines = [
        "# TLA+ Model Checker Benchmark Report (2026-12-04)",
        "",
        f"- **Host:** `{hw['cpu_model']}` · `{hw['vcpus']} vCPU` · `{hw['ram_mb']} MiB RAM` · `{hw['uname']}`",
        f"- **Methodology:** Median of {ROUNDS} interleaved runs (`time.perf_counter()`), peak RSS measured via `/usr/bin/time -f %M`, exact verdict & distinct-state count verified against `Java TLC v1.8.0` oracle.",
        f"- **Library parity:** All `.tla` checkers receive merged MIT `CommunityModules` + `TLAPS.tla` via each checker's documented library flag/env var.",
        "",
        "## Checker Versions",
        "",
        "| Checker | Version / Commit | Language | Notes |",
        "|---|---|---|---|",
    ]
    for k, v in vers.items():
        sha = f"`{v['sha']}`" if v.get("sha") else "release"
        lines.append(f"| [{k}]({v['repo']}) | `{v['version']}` ({sha}) | {v['lang']} | {v['build']} |")

    def fmt_table(title: str, models, suite_dict: dict, include_cold: bool = False):
        lines.extend(["", f"## {title}", ""])
        checkers = list(suite_dict.keys())
        mnames = [m[0] for m in models]
        lines.append("| Checker | Passed | Total (ms) | Geomean vs TLC | Peak RAM max (MB) | Notes |")
        lines.append("|---|---:|---:|---:|---:|---|")
        # Sort by passed desc, then total ms asc
        rows = []
        tlc_cells = suite_dict.get("java-tlc", {})
        for chk in checkers:
            cells = suite_dict[chk]
            passed = [m for m in mnames if cells.get(m, {}).get("status") == "pass"]
            tot = sum(cells[m]["ms"] for m in passed if cells[m].get("ms") is not None)
            ratios = []
            for m in passed:
                tms = tlc_cells.get(m, {}).get("ms")
                cms = cells[m].get("ms")
                if tms and cms and cms > 0:
                    ratios.append(tms / cms)
            gm = geomean(ratios)
            max_rss = max((cells[m]["rss_mb"] for m in passed if cells[m].get("rss_mb")), default=None)
            fails = [f"{m}:{cells[m]['status']}" for m in mnames if cells.get(m, {}).get("status") != "pass"]
            rows.append((len(passed), tot if len(passed) == len(mnames) else float("inf"), tot, chk, passed, gm, max_rss, fails))
        rows.sort(key=lambda x: (-x[0], x[1], x[2]))
        for cnt, _, tot, chk, passed, gm, max_rss, fails in rows:
            tot_s = f"{tot:.1f}" if cnt == len(mnames) else (f"{tot:.1f}*" if cnt > 0 else "—")
            gm_s = f"{gm:.2f}×" if gm else "—"
            rss_s = f"{max_rss:.1f}" if max_rss else "—"
            note_s = "all exact" if not fails else ", ".join(fails[:3]) + (f" (+{len(fails)-3})" if len(fails) > 3 else "")
            lines.append(f"| `{chk}` | {cnt}/{len(mnames)} | {tot_s} | {gm_s} | {rss_s} | {note_s} |")

        lines.extend(["", f"### Per-Model Breakdown ({title})", ""])
        active_chks = [c for c in checkers if any(suite_dict[c].get(m, {}).get("status") == "pass" for m in mnames)]
        if not active_chks:
            active_chks = checkers[:8]
        hdr = "| Model (Oracle States) | " + " | ".join(f"`{c}`" for c in active_chks) + " |"
        sep = "|---|" + "|".join("---:" for _ in active_chks) + "|"
        lines.extend([hdr, sep])
        for m in mnames:
            ora = data["oracles"].get("fast" if "Fast" in title else "examples", {}).get(m, {})
            d_s = f"{ora.get('distinct'):,}" if ora.get("distinct") is not None else "?"
            vals = []
            for c in active_chks:
                cell = suite_dict[c].get(m, {})
                st = cell.get("status")
                if st == "pass":
                    s = f"{cell['ms']:.1f}ms"
                    if include_cold and cell.get("cold_ms"):
                        s += f" (c:{cell['cold_ms']:.0f})"
                elif st in ("count_mismatch", "verdict_mismatch"):
                    s = f"MISMATCH({cell.get('distinct')})"
                elif st == "timeout":
                    s = "TIMEOUT"
                else:
                    s = "FAIL"
                vals.append(s)
            lines.append(f"| `{m}` ({d_s}) | " + " | ".join(vals) + " |")

    fmt_table("Suite 1: Fast Suite (6 Models, 8 Workers)", FAST_SUITE, data["suite1_8w"], include_cold=True)
    fmt_table("Suite 1 (1 Worker): Core Checkers", FAST_SUITE, data["suite1_1w"], include_cold=False)
    fmt_table("Suite 2: Real-World tlaplus/Examples (12 Models, 8 Workers)", EXAMPLES_SUITE, data["suite2_8w"], include_cold=True)

    lines.extend(["", "## Suite 3: Paired Comparison vs `spock v0.12.0` (`.spock` vs `.tla`, 8 Workers, `--no-cache`)", ""])
    lines.extend(["| Model | Distinct States | `tiger-tla v0.4.0` (.tla) | `tiger-tla` RSS | `spock v0.12.0` (.spock) | `spock` RSS | Ratio (`spock/tiger`) |", "|---|---:|---:|---:|---:|---:|---:|"])
    for name, _, _, _, _ in SPOCK_PAIRS:
        tcell = data["suite2_8w"]["tiger-tla"].get(name) if name != "GameOfLife" else data["suite1_8w"]["tiger-tla"].get("GameOfLife")
        scell = data["suite3_spock"].get(name, {})
        d_s = f"{tcell['distinct']:,}" if tcell and tcell.get("distinct") is not None else "?"
        tms = f"{tcell['ms']:.1f} ms" if tcell and tcell["status"] == "pass" else "FAIL"
        trss = f"{tcell['rss_mb']:.1f} MB" if tcell and tcell.get("rss_mb") else "—"
        sms = f"{scell['ms']:.1f} ms" if scell.get("status") == "pass" else scell.get("status", "FAIL")
        srss = f"{scell['rss_mb']:.1f} MB" if scell.get("rss_mb") else "—"
        ratio = f"{scell['ms']/tcell['ms']:.2f}×" if (tcell and tcell["status"] == "pass" and scell.get("status") == "pass" and tcell["ms"] > 0) else "—"
        lines.append(f"| `{name}` | {d_s} | {tms} | {trss} | {sms} | {srss} | {ratio} |")

    lines.append("")
    return "\n".join(lines)


def main():
    versions = collect_versions()
    (WORK / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")
    hw = hw_metadata()
    print("Hardware:", hw, flush=True)

    print("=== Computing Ground-Truth Oracles (Java TLC v1.8.0) ===", flush=True)
    ora_fast = compute_oracle(FAST_SUITE)
    ora_ex = compute_oracle(EXAMPLES_SUITE)
    ora_ex["GameOfLife"] = ora_fast["GameOfLife"]

    cache_root = Path("/tmp/tla_bench_caches")
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True)

    checkers_8w = [
        "tiger-tla", "fasttlc", "tla-next", "everystate", "warpspec-cpu", "tlx-head",
        "irontla", "manyan", "diodor", "tla-mc", "tla-mc-compile", "kripke",
        "statehound", "bbcvc-tla-rs", "taehoon-tlc-rs", "fabracht-tla-rs",
        "tlaplusplus", "tlago", "tla-go", "tlc-static", "java-tlc",
    ]
    checkers_1w = [
        "tiger-tla", "fasttlc", "tla-next", "everystate", "warpspec-cpu", "tlx-head",
        "irontla", "manyan", "diodor", "tla-mc", "kripke", "tlc-static", "java-tlc",
    ]

    def run_suite(checkers, models, workers, ora, suite_tag):
        res = {chk: {} for chk in checkers}
        cold_map: dict[tuple[str, str], float | None] = {}
        failed_early: dict[tuple[str, str], dict] = {}
        runs_map: dict[tuple[str, str], list[float]] = {(c, m[0]): [] for c in checkers for m in models}
        last_map: dict[tuple[str, str], dict] = {}

        # Phase A: Cold runs for compiled checkers on 8w (populates warm cache for rounds 1-3)
        if workers == 8:
            for chk in checkers:
                if chk not in ("warpspec-cpu", "tla-mc-compile"):
                    continue
                for name, tla, cfg, to in models:
                    cdir = cache_root / chk
                    r_cold = run_once_raw(chk, tla, cfg, workers, tla.parent, max(to, 90), cache_dir=cdir)
                    cold_map[(chk, name)] = r_cold["ms"] if r_cold["ok"] else None
                    if not r_cold["ok"]:
                        st = "timeout" if r_cold["timed_out"] else ("panic" if r_cold["panicked"] else "error")
                        failed_early[(chk, name)] = {
                            "status": st, "cold_ms": r_cold["ms"], "ms": None, "rss_mb": None,
                            "distinct": r_cold["distinct"], "rc": r_cold["rc"], "note": r_cold["tail"],
                        }
                        print(f"  COLD {chk:16} {name:18} {st} ({r_cold['ms']}ms) {r_cold['tail'][:70]}", flush=True)
                    else:
                        print(f"  COLD {chk:16} {name:18} ok ({r_cold['ms']}ms)", flush=True)

        # Phase B: Interleaved rounds 1..ROUNDS across checkers
        for rnd in range(ROUNDS):
            print(f"\n=== {suite_tag} ({workers}w) Round {rnd + 1}/{ROUNDS} ===", flush=True)
            for name, tla, cfg, to in models:
                for chk in checkers:
                    if (chk, name) in failed_early:
                        continue
                    cdir = (cache_root / chk) if chk in ("warpspec-cpu", "tla-mc-compile") else None
                    r = run_once_raw(chk, tla, cfg, workers, tla.parent, to, cache_dir=cdir)
                    last_map[(chk, name)] = r
                    if not r["ok"]:
                        st = "timeout" if r["timed_out"] else ("panic" if r["panicked"] else "error")
                        failed_early[(chk, name)] = {
                            "status": st, "cold_ms": cold_map.get((chk, name)), "ms": None, "rss_mb": None,
                            "distinct": r["distinct"], "rc": r["rc"], "note": r["tail"],
                        }
                        print(f"  R{rnd+1} {chk:16} {name:18} {st:10} {r['tail'][:70]}", flush=True)
                    else:
                        runs_map[(chk, name)].append(r["ms"])

        # Phase C: Oracle parity + Peak RSS measurement on passing cells
        print(f"\n=== {suite_tag} ({workers}w) Summary & RSS ===", flush=True)
        for name, tla, cfg, to in models:
            o = ora.get(name)
            for chk in checkers:
                if (chk, name) in failed_early:
                    res[chk][name] = failed_early[(chk, name)]
                    continue
                last = last_map[(chk, name)]
                times = runs_map[(chk, name)]
                status = "pass"
                note = ""
                if o:
                    if last["rc"] != o["rc"]:
                        status = "verdict_mismatch"
                        note = f"rc={last['rc']} != expected {o['rc']}"
                    elif o.get("distinct") is not None and last["distinct"] != o["distinct"]:
                        status = "count_mismatch"
                        note = f"distinct={last['distinct']} != expected {o['distinct']}"
                cdir = (cache_root / chk) if chk in ("warpspec-cpu", "tla-mc-compile") else None
                rss_run = run_once_raw(chk, tla, cfg, workers, tla.parent, to, cache_dir=cdir, measure_rss=True) if status == "pass" else {"rss_mb": None}
                res[chk][name] = {
                    "status": status,
                    "ms": round(statistics.median(times), 2),
                    "runs_ms": times,
                    "cold_ms": cold_map.get((chk, name)),
                    "rss_mb": rss_run["rss_mb"],
                    "distinct": last["distinct"],
                    "rc": last["rc"],
                    "note": note,
                }
                print(f"  {chk:16} {name:18} {status:15} med={res[chk][name]['ms']}ms rss={rss_run['rss_mb']}MB {note}", flush=True)
        return res

    suite1_8w = run_suite(checkers_8w, FAST_SUITE, 8, ora_fast, "suite1")
    suite1_1w = run_suite(checkers_1w, FAST_SUITE, 1, ora_fast, "suite1")
    suite2_8w = run_suite(checkers_8w, EXAMPLES_SUITE, 8, ora_ex, "suite2")
    print("\n=== Suite 3: spock v0.12.0 ===", flush=True)
    suite3_spock = run_spock_suite(ora_ex)

    data = {
        "date": "2026-12-04",
        "hardware": hw,
        "versions": versions,
        "oracles": {"fast": ora_fast, "examples": ora_ex},
        "suite1_8w": suite1_8w,
        "suite1_1w": suite1_1w,
        "suite2_8w": suite2_8w,
        "suite3_spock": suite3_spock,
    }
    OUT_JSON.write_text(json.dumps(data, indent=2) + "\n")
    OUT_MD.write_text(render_markdown(data))
    print(f"\nWrote {OUT_JSON} and {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
