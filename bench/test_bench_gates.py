#!/usr/bin/env python3
"""Unit tests for the benchmark correctness qualification gates.

Covers bench/boat_autoresearch.py (Store + DeadlockGate + LivenessGate bug gates, state-count
parity, Java TLC oracle pinning, Bucket 2A cold/warm rendering incl. tiger-tla-aot, FuzzTLA
annotations, backward-compatible --rebuild-views of Runs 1-16) and the verdict parity gates of
bench/symbolic_bench.py (Buckets 4A / 4B / 2B).

Run:  python3 -m unittest -v bench/test_bench_gates.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bar = _load("boat_autoresearch")
sb = _load("symbolic_bench")

FAST_COUNTS = {"Pipeline36": 4209, "Commit": 282251, "GameOfLife": 65536, "Philosophers": 128889, "Queue": 44044}
SUITE2_COUNTS = {
    "MCLamportMutex": 724274, "Barriers": 29279, "MCVoting": 6752, "MCBinarySearch": 27953,
    "MCDisruptor_MPMC": 112929, "PaxosCommit": 1321761, "EWD998Small": 1520618, "MCbtree": 374727,
    "FastPaxos": 25617, "SpanTree": 1236, "cf1s_folklore": 2057174, "TLCSailfish1": 109604,
}
GATE_RC = {"Store": 12, "DeadlockGate": 11, "LivenessGate": 13}


def cell(ms=10.0, status="pass", rc=0, distinct=None, cold_ms=None, rss=5.0):
    return {"status": status, "ms": ms if status == "pass" else None, "runs_ms": [ms], "cold_ms": cold_ms,
            "rss_mb": rss if status == "pass" else None, "distinct": distinct, "generated": None, "rc": rc, "note": ""}


def suite1_cells(ms=10.0, gates=("Store", "DeadlockGate", "LivenessGate"), overrides=None, cold_ms=None):
    cells = {m: cell(ms, distinct=d, cold_ms=cold_ms) for m, d in FAST_COUNTS.items()}
    for g in gates:
        cells[g] = cell(1.0, rc=GATE_RC[g])
    for k, v in (overrides or {}).items():
        if v is None:
            cells.pop(k, None)
        else:
            cells[k] = v
    return cells


def suite2_cells(ms=100.0, overrides=None, cold_ms=None):
    cells = {m: cell(ms, distinct=d, cold_ms=cold_ms) for m, d in SUITE2_COUNTS.items()}
    cells.update(overrides or {})
    return cells


def raw_run(s1: dict, s2: dict, versions: dict | None = None, strict: bool = True) -> dict:
    fast = {m: {"rc": 0, "distinct": d} for m, d in FAST_COUNTS.items()}
    fast["Store"] = {"rc": 12, "distinct": None}
    oracles = {"fast": fast, "examples": {m: {"rc": 0, "distinct": d} for m, d in SUITE2_COUNTS.items()}}
    if strict:
        fast["DeadlockGate"] = {"rc": 11, "distinct": None}
        fast["LivenessGate"] = {"rc": 13, "distinct": None}
        oracles["gates"] = {"Store": {"rc": 12, "status": "invariant"},
                            "DeadlockGate": {"rc": 11, "status": "deadlock"},
                            "LivenessGate": {"rc": 13, "status": "property"}}
    return {"profile": "test", "rounds": 3, "hardware": {"cpu_model": "AMD EPYC", "vcpus": 8, "ram_mb": 16000, "uname": "Linux"},
            "versions": versions or {}, "oracles": oracles, "suite1_8w": s1, "suite1_1w": {}, "suite2_8w": s2,
            "suite2_1w_focus": {}, "suite3_spock": {}}


class RenderSandbox:
    """Point boat_autoresearch's output paths at a temp dir and render one synthetic run."""

    def __init__(self, raw: dict):
        self.raw = raw

    def __enter__(self):
        self.td = Path(tempfile.mkdtemp(prefix="bench_gates_test_"))
        (self.td / "bench" / "runs").mkdir(parents=True)
        (self.td / "bench" / "runs" / "run.json").write_text(json.dumps(self.raw))
        self.patches = [
            mock.patch.object(bar, "REPO_ROOT", self.td),
            mock.patch.object(bar, "PROGRESSION_MD", self.td / "bench" / "PROGRESSION.md"),
            mock.patch.object(bar, "BASELINE_2026_12_04", self.td / "missing.json"),
        ]
        for p in self.patches:
            p.start()
        entry = {"timestamp_utc": "2026-12-09T00:00:00Z", "tag": "t", "git_sha": "abc1234", "raw_file": "bench/runs/run.json",
                 "notes": "", "hardware": self.raw["hardware"], "summary": bar.summarize_raw(self.raw)}
        bar.write_progression_md([entry])
        self.md = (self.td / "bench" / "PROGRESSION.md").read_text()
        return self

    def section(self, title_prefix: str) -> str:
        start = self.md.index(title_prefix)
        nxt = self.md.find("\n### ", start + 1)
        nxt2 = self.md.find("\n## ", start + 1)
        ends = [x for x in (nxt, nxt2) if x != -1]
        return self.md[start:min(ends) if ends else len(self.md)]

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.td, ignore_errors=True)


def checkers_in(classified: dict, key: str) -> list[str]:
    return [r["chk"] for r in classified[key]]


class GateDetectionTests(unittest.TestCase):
    def test_legacy_run_is_store_only(self):
        raw = raw_run({"tiger-tla": suite1_cells(gates=("Store",))}, {}, strict=False)
        self.assertEqual(bar.run_gate_models(raw), (["Store"], False))

    def test_run_recording_gates_is_strict(self):
        raw = raw_run({"tiger-tla": suite1_cells()}, {})
        self.assertEqual(bar.run_gate_models(raw), (["Store", "DeadlockGate", "LivenessGate"], True))

    def test_strict_detected_from_cells_without_oracle_table(self):
        raw = raw_run({"x": suite1_cells()}, {}, strict=False)
        self.assertTrue(bar.run_gate_models(raw)[1])

    def test_gate_expected_codes(self):
        self.assertEqual(bar.GATE_EXPECTED_RC, {"Store": 12, "DeadlockGate": 11, "LivenessGate": 13})
        statuses = {n: st for n, _rc, st, _w in bar.BUG_GATES}
        self.assertEqual(statuses["DeadlockGate"], "deadlock")
        self.assertEqual(statuses["LivenessGate"], "property")


class Suite1QualificationTests(unittest.TestCase):
    gates = ["Store", "DeadlockGate", "LivenessGate"]

    def classify(self, s1, vers=None, strict=True):
        return bar.classify_suite1(s1, vers or {}, self.gates if strict else ["Store"], strict)

    def test_all_pass_qualifies(self):
        c = self.classify({"tiger-tla": suite1_cells(), "fasttlc": suite1_cells(20.0)})
        self.assertEqual(checkers_in(c, "qual"), ["tiger-tla", "fasttlc"])
        self.assertEqual(c["disq"], [])

    def test_count_mismatch_disqualifies(self):
        bad = cell(5.0, status="count_mismatch", distinct=128000)
        c = self.classify({"tlx-head": suite1_cells(overrides={"Philosophers": bad})})
        self.assertEqual(checkers_in(c, "disq"), ["tlx-head"])
        self.assertIn("Philosophers:count_mismatch", c["disq"][0]["fails"])

    def test_store_failure_disqualifies(self):
        c = self.classify({"tla-next": suite1_cells(overrides={"Store": cell(1.0, status="error", rc=255)})})
        self.assertEqual(checkers_in(c, "disq"), ["tla-next"])
        self.assertEqual(c["disq"][0]["fails"], ["Store:error (rc=255, expected 12)"])

    def test_deadlock_gate_failure_disqualifies(self):
        # A checker that silently defaults to -deadlock reports success (rc=0).
        c = self.classify({"silent": suite1_cells(overrides={"DeadlockGate": cell(1.0, status="verdict_mismatch", rc=0)})})
        self.assertEqual(checkers_in(c, "disq"), ["silent"])
        self.assertEqual(c["disq"][0]["fails"], ["DeadlockGate:verdict_mismatch (rc=0, expected 11)"])

    def test_liveness_gate_failure_disqualifies(self):
        # A checker that silently skips PROPERTIES reports success (rc=0).
        c = self.classify({"noliv": suite1_cells(overrides={"LivenessGate": cell(1.0, status="verdict_mismatch", rc=0)})})
        self.assertEqual(checkers_in(c, "disq"), ["noliv"])
        self.assertEqual(c["disq"][0]["fails"], ["LivenessGate:verdict_mismatch (rc=0, expected 13)"])

    def test_missing_gate_in_strict_run_disqualifies(self):
        c = self.classify({"partial": suite1_cells(overrides={"LivenessGate": None})})
        self.assertEqual(checkers_in(c, "disq"), ["partial"])
        self.assertIn("LivenessGate:not run (expected rc=13)", c["disq"][0]["fails"])

    def test_multiple_gate_failures_all_reported(self):
        s1 = suite1_cells(overrides={"DeadlockGate": cell(1.0, status="verdict_mismatch", rc=0),
                                     "LivenessGate": cell(1.0, status="timeout", rc=None)})
        fails = self.classify({"x": s1})["disq"][0]["fails"]
        self.assertEqual([f.split(":")[0] for f in fails], ["DeadlockGate", "LivenessGate"])

    def test_wrong_rc_with_pass_status_still_fails_gate(self):
        c = self.classify({"x": suite1_cells(overrides={"DeadlockGate": cell(1.0, rc=12)})})
        self.assertEqual(checkers_in(c, "disq"), ["x"])

    def test_java_tlc_is_pinned_oracle_even_when_failing(self):
        s1 = suite1_cells(overrides={"LivenessGate": cell(1.0, status="error", rc=255),
                                     "Queue": cell(1.0, status="timeout")})
        c = self.classify({"java-tlc": s1, "tiger-tla": suite1_cells()}, vers={"java-tlc": {"mode": "oracle"}})
        self.assertEqual(c["oracle"]["chk"], "java-tlc")
        self.assertNotIn("java-tlc", checkers_in(c, "qual") + checkers_in(c, "disq"))

    def test_mode_oracle_is_pinned(self):
        c = self.classify({"ref": suite1_cells()}, vers={"ref": {"mode": "oracle"}})
        self.assertEqual(c["oracle"]["chk"], "ref")

    def test_legacy_store_only_ignores_absent_new_gates(self):
        c = self.classify({"old": suite1_cells(gates=("Store",))}, strict=False)
        self.assertEqual(checkers_in(c, "qual"), ["old"])
        self.assertEqual(c["qual"][0]["store_s"], "rc=12 (1.0 ms)")

    def test_legacy_store_failure_text_unchanged(self):
        s1 = suite1_cells(gates=(), overrides={"Store": cell(1.0, status="error", rc=1)})
        c = self.classify({"tla-next": s1}, strict=False)
        self.assertEqual(c["disq"][0]["store_s"], "FAIL(error)")
        self.assertEqual(c["disq"][0]["fails"], ["Store:error"])

    def test_ranking_sorted_by_total(self):
        c = self.classify({"slow": suite1_cells(50.0), "fast": suite1_cells(5.0)})
        self.assertEqual(checkers_in(c, "qual"), ["fast", "slow"])


class Suite2QualificationTests(unittest.TestCase):
    gates = ["Store", "DeadlockGate", "LivenessGate"]

    def test_count_mismatch_disqualifies(self):
        s2 = {"x": suite2_cells(overrides={"MCbtree": cell(1.0, status="count_mismatch")})}
        c = bar.classify_suite2(s2, {"x": suite1_cells()}, {}, {}, self.gates, True)
        self.assertEqual(checkers_in(c, "disq"), ["x"])
        self.assertIn("MCbtree:count_mismatch", c["disq"][0]["fails"])

    def test_strict_gate_failure_disqualifies_in_1b(self):
        s1 = {"x": suite1_cells(overrides={"DeadlockGate": cell(1.0, status="verdict_mismatch", rc=0)}),
              "tiger-tla": suite1_cells()}
        s2 = {"x": suite2_cells(50.0), "tiger-tla": suite2_cells(100.0)}
        c = bar.classify_suite2(s2, s1, {}, {}, self.gates, True)
        self.assertEqual(checkers_in(c, "qual"), ["tiger-tla"])
        self.assertEqual(checkers_in(c, "disq"), ["x"])
        self.assertEqual(c["disq"][0]["fails"], ["DeadlockGate:verdict_mismatch (rc=0, expected 11)"])

    def test_strict_checker_without_suite1_cells_disqualifies(self):
        c = bar.classify_suite2({"only2": suite2_cells()}, {}, {}, {}, self.gates, True)
        self.assertEqual(checkers_in(c, "disq"), ["only2"])
        self.assertEqual(len(c["disq"][0]["fails"]), 3)

    def test_legacy_1b_does_not_apply_bug_gates(self):
        # Run 16: tla-next failed Store in 1A but ranked #3 in 1B. That must not change.
        s1 = {"tla-next": suite1_cells(gates=(), overrides={"Store": cell(1.0, status="error", rc=1)})}
        c = bar.classify_suite2({"tla-next": suite2_cells()}, s1, {}, {}, ["Store"], False)
        self.assertEqual(checkers_in(c, "qual"), ["tla-next"])

    def test_oracle_pinned_and_geomean_vs_tlc(self):
        tlc = suite2_cells(400.0)
        c = bar.classify_suite2({"java-tlc": tlc, "tiger-tla": suite2_cells(100.0)}, {"tiger-tla": suite1_cells()},
                                {"java-tlc": {"mode": "oracle"}}, tlc, self.gates, True)
        self.assertEqual(c["oracle"]["chk"], "java-tlc")
        self.assertAlmostEqual(c["qual"][0]["gm"], 4.0)


class RenderTests(unittest.TestCase):
    def strict_raw(self):
        vers = {"java-tlc": {"mode": "oracle"}, "warpspec-warm": {"mode": "jit_cached"},
                "tiger-tla-aot": {"mode": "aot_cached"}}
        s1 = {
            "tiger-tla": suite1_cells(2.0),
            "silent-deadlock": suite1_cells(1.0, overrides={"DeadlockGate": cell(1.0, status="verdict_mismatch", rc=0)}),
            "no-liveness": suite1_cells(1.5, overrides={"LivenessGate": cell(1.0, status="verdict_mismatch", rc=0)}),
            "java-tlc": suite1_cells(500.0),
            "warpspec-cold": suite1_cells(60.0),
            "warpspec-warm": suite1_cells(40.0),
            "tiger-tla-aot": suite1_cells(1.0, cold_ms=30.0),
        }
        s2 = {
            "tiger-tla": suite2_cells(100.0),
            "silent-deadlock": suite2_cells(90.0),
            "no-liveness": suite2_cells(95.0),
            "java-tlc": suite2_cells(2000.0),
            "warpspec-cold": suite2_cells(3000.0),
            "warpspec-warm": suite2_cells(400.0),
            "tiger-tla-aot": suite2_cells(80.0, cold_ms=250.0),
        }
        return raw_run(s1, s2, vers)

    def test_strict_render_dnq_tables_have_exact_reasons(self):
        with RenderSandbox(self.strict_raw()) as sb_:
            b1a = sb_.section("### Bucket 1A")
            self.assertIn("| `Store` | `DeadlockGate` | `LivenessGate` |", b1a)
            self.assertIn("| 1 | **`tiger-tla`** | 5/5 | **10.0** |", b1a)
            self.assertRegex(b1a, r"\| `silent-deadlock` \| 5/5 \|.*\| DeadlockGate:verdict_mismatch \(rc=0, expected 11\) \|")
            self.assertRegex(b1a, r"\| `no-liveness` \| 5/5 \|.*\| LivenessGate:verdict_mismatch \(rc=0, expected 13\) \|")
            self.assertIn("| oracle | `java-tlc` |", b1a)
            b1b = sb_.section("### Bucket 1B")
            self.assertIn("all exact + 3/3 bug gates", b1b)
            self.assertIn("| `silent-deadlock` | 12/12 | DeadlockGate:verdict_mismatch (rc=0, expected 11) |", b1b)
            self.assertIn("| `no-liveness` | 12/12 | LivenessGate:verdict_mismatch (rc=0, expected 13) |", b1b)
            self.assertNotRegex(b1b, r"\| \d+ \| `silent-deadlock`")
            self.assertIn("| oracle | `java-tlc` | 12/12 |", b1b)

    def test_bucket2a_renders_cold_and_warm_side_by_side(self):
        with RenderSandbox(self.strict_raw()) as sb_:
            b2a = sb_.section("### Bucket 2A")
            # tiger-tla-aot warm 12*80=960, cold 12*250=3000; warpspec warm 4800, cold from -cold 36000
            self.assertIn("| `tiger-tla-aot` | Examples (12) | 12/12 | 960.0 | 3000.0 |", b2a)
            self.assertIn("| `warpspec-warm` | Examples (12) | 12/12 | 4800.0 | 36000.0 |", b2a)
            self.assertLess(b2a.index("`tiger-tla-aot` | Examples"), b2a.index("`warpspec-warm` | Examples"))
            self.assertIn("| `tiger-tla-aot` | Quick (5) | 5/5 | 5.0 | 150.0 |", b2a)
            self.assertIn("| `warpspec-warm` | Quick (5) | 5/5 | 200.0 | 300.0 |", b2a)
            self.assertIn("--aot --no-aot-cache", b2a)
            self.assertIn("Gates: Store rc=12", b2a)
            self.assertNotIn("**DNQ** —", b2a)
            self.assertLess(b2a.index("`tiger-tla-aot` | Quick"), b2a.index("`warpspec-warm` | Quick"))
            # Warm/AOT checkers never leak into Bucket 1 rankings.
            self.assertNotIn("tiger-tla-aot", sb_.section("### Bucket 1B"))

    def test_bucket2a_warm_checker_failing_gate_is_marked_dnq(self):
        raw = self.strict_raw()
        raw["suite1_8w"]["tiger-tla-aot"]["LivenessGate"] = cell(1.0, status="verdict_mismatch", rc=0)
        with RenderSandbox(raw) as sb_:
            b2a = sb_.section("### Bucket 2A")
            self.assertIn("**DNQ** — LivenessGate:verdict_mismatch (rc=0, expected 13)", b2a)

    def test_fuzztla_annotations_only_verified_facts(self):
        with RenderSandbox(self.strict_raw()) as sb_:
            fz = sb_.section("### FuzzTLA Differential Conformance")
            self.assertIn("| `tiger-tla` | 0 wrong verdicts across 5 local campaigns (2,650+ specs)", fz)
            self.assertIn("arXiv:2612.06013", fz)
            self.assertIn("PR #475", fz)
            self.assertIn("| `silent-deadlock` | — |", fz)
        self.assertEqual(
            set(bar.FUZZTLA_CONFORMANCE),
            {"tiger-tla", "java-tlc", "manyan", "everystate", "warpspec-cold", "warpspec-warm", "tlx-head"},
        )

    def test_summary_records_gate_codes_only_for_strict_runs(self):
        strict = bar.summarize_raw(self.strict_raw())
        self.assertEqual((strict["deadlock_gate_rc"], strict["liveness_gate_rc"]), (11, 13))
        self.assertTrue(strict["tiger_gates_ok"])
        self.assertEqual(strict["aot_suite2_8w_cold_ms"], 3000.0)
        legacy = bar.summarize_raw(raw_run({"tiger-tla": suite1_cells(gates=("Store",))}, {}, strict=False))
        self.assertNotIn("deadlock_gate_rc", legacy)


class BackwardCompatibilityTests(unittest.TestCase):
    """--rebuild-views on the real historical bench/history.jsonl (Runs 1-16)."""

    def setUp(self):
        self.entries = bar.load_history()
        if not self.entries:
            self.skipTest("bench/history.jsonl not present")

    def test_historical_runs_have_no_expanded_gate_keys(self):
        for e in self.entries[:16]:
            raw_path = REPO / e["raw_file"]
            if raw_path.exists():
                raw = json.loads(raw_path.read_text())
                self.assertFalse(bar.run_gate_models(raw)[1], e["tag"])
        for e in self.entries[16:]:
            raw_path = REPO / e["raw_file"]
            if raw_path.exists():
                raw = json.loads(raw_path.read_text())
                self.assertTrue(bar.run_gate_models(raw)[1], e["tag"])

    def test_rebuild_views_preserves_every_committed_line(self):
        committed = (BENCH / "PROGRESSION.md").read_text().splitlines()
        with tempfile.TemporaryDirectory() as td:
            out_md, out_tsv = Path(td) / "P.md", Path(td) / "h.tsv"
            with mock.patch.object(bar, "PROGRESSION_MD", out_md), mock.patch.object(bar, "HISTORY_TSV", out_tsv):
                bar.write_tsv(self.entries)
                bar.write_progression_md(self.entries)
            rebuilt = out_md.read_text().splitlines()
            self.assertEqual(out_tsv.read_text(), (BENCH / "history.tsv").read_text())
        # Every committed line still appears, in order (new sections are purely additive).
        it = iter(rebuilt)
        missing = [ln for ln in committed if not any(ln == r for r in it)]
        self.assertEqual(missing, [], "rebuild-views changed historical output")

    def test_latest_historical_leaderboards_unchanged(self):
        latest = self.entries[-1]
        raw_path = REPO / latest["raw_file"]
        if not raw_path.exists():
            self.skipTest("latest raw artifact missing")
        raw = json.loads(raw_path.read_text())
        gates, strict = bar.run_gate_models(raw)
        c1 = bar.classify_suite1(raw["suite1_8w"], raw.get("versions", {}), gates, strict)
        if latest["tag"] == "waves25-28":
            self.assertEqual(checkers_in(c1, "qual")[0], "tiger-tla")
            self.assertIn("tla-next", checkers_in(c1, "disq"))
            tlc = raw["suite2_8w"].get("java-tlc", {})
            c2 = bar.classify_suite2(raw["suite2_8w"], raw["suite1_8w"], raw.get("versions", {}), tlc, gates, strict)
            self.assertEqual(checkers_in(c2, "qual")[:3], ["tiger-tla", "tlx-head", "tla-next"])

    def test_cli_rebuild_views_runs(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(bar, "PROGRESSION_MD", Path(td) / "P.md"), \
                 mock.patch.object(bar, "HISTORY_TSV", Path(td) / "h.tsv"), \
                 mock.patch.object(sys, "argv", ["boat_autoresearch.py", "--rebuild-views"]):
                bar.main()
            self.assertIn("## Progression History (Bucket 1: Immediate CPU)", (Path(td) / "P.md").read_text())


class RemoteRunnerWiringTests(unittest.TestCase):
    def setUp(self):
        self.ns: dict = {"__name__": "remote_runner_under_test"}
        exec(compile(bar.REMOTE_RUNNER_PY, "remote_runner.py", "exec"), self.ns)

    def test_gates_in_fast_suite_with_expected_rc(self):
        rows = {r[0]: r for r in self.ns["FAST_SUITE"]}
        self.assertEqual(rows["Store"][4], 12)
        self.assertEqual(rows["DeadlockGate"][4], 11)
        self.assertEqual(rows["LivenessGate"][4], 13)
        self.assertEqual(rows["DeadlockGate"][1], "bench-gates/DeadlockGate.tla")
        self.assertEqual(self.ns["GATE_STATUS"], {"Store": "invariant", "DeadlockGate": "deadlock", "LivenessGate": "property"})

    def test_no_checker_disables_deadlock_or_properties(self):
        build = self.ns["build_cmd"]
        p = Path("/x/Spec.tla")
        for chk in ["tiger-tla", "tiger-tla-aot", "tiger-tla-aot-cold", "fasttlc", "everystate", "tla-next", "manyan",
                    "taehoon-tlc-rs", "diodor", "tlx-head", "tla-mc", "warpspec-cold", "warpspec-warm", "java-tlc"]:
            cmd, _ = build(chk, p, p.with_suffix(".cfg"), 8, Path("/tmp/wd"), cache_dir=Path("/tmp/c"))
            self.assertNotIn("-deadlock", cmd, chk)
            self.assertNotIn("--no-deadlock", cmd, chk)

    def test_aot_cold_and_warm_flags(self):
        build = self.ns["build_cmd"]
        p = Path("/x/Spec.tla")
        self.ns["_TIGER_HELP"] = "  --aot  ahead-of-time\n  --no-aot-cache  skip\n  --aot-cache-dir DIR  cache\n"
        cold, _ = build("tiger-tla-aot-cold", p, p, 8, Path("/w"), cache_dir=None)
        warm, env = build("tiger-tla-aot", p, p, 8, Path("/w"), cache_dir=Path("/c"))
        self.assertEqual(cold[1:3], ["--aot", "--no-aot-cache"])
        self.assertIn("--aot", warm)
        self.assertNotIn("--no-aot-cache", warm)
        self.assertEqual(warm[warm.index("--aot-cache-dir") + 1], "/c")
        self.assertEqual(env["XDG_CACHE_HOME"], "/c")

    def test_aot_detection_from_help(self):
        self.ns["_TIGER_HELP"] = "  --auto-symmetry  ...\n  --auto-cfg ...\n"
        self.assertFalse(self.ns["aot_supported"]())
        self.ns["_TIGER_HELP"] = "  --aot                 compile spec ahead of time\n"
        self.assertTrue(self.ns["aot_supported"]())

    def test_judge_checks_verdict_then_count(self):
        judge = self.ns["judge"]
        base = {"ok": True, "timed_out": False, "panicked": False, "tail": ""}
        self.assertEqual(judge({**base, "rc": 0, "distinct": 5}, 11, None)[0], "verdict_mismatch")
        self.assertEqual(judge({**base, "rc": 0, "distinct": 5}, 0, 6)[0], "count_mismatch")
        self.assertEqual(judge({**base, "rc": 11, "distinct": 4}, 11, None)[0], "pass")

    def test_pack_includes_gate_fixtures(self):
        self.assertIn("examples/bench-gates", bar.PACK_INCLUDE_PATHS)

    def test_gate_fixtures_exist_and_never_disable_checks(self):
        gates = REPO / "examples" / "bench-gates"
        for name in ("DeadlockGate", "LivenessGate"):
            self.assertTrue((gates / f"{name}.tla").exists())
            cfg = (gates / f"{name}.cfg").read_text()
            body = "\n".join(ln for ln in cfg.splitlines() if not ln.strip().startswith("\\*"))
            self.assertNotIn("CHECK_DEADLOCK", body)
        self.assertRegex((gates / "LivenessGate.cfg").read_text(), r"(?m)^PROPERTIES\s+Reach2")
        for name in ("DeadlockGate", "LivenessGate"):
            src = (gates / f"{name}.tla").read_text()
            self.assertIsNone(re.search(r"EXTENDS[^\n]*(TLCExt|IOUtils|Functions|SequencesExt|Apalache)", src))


class SymbolicBenchParityTests(unittest.TestCase):
    def test_symbolic_proved_is_safe(self):
        j = {"status": "ok", "symbolic_proved": True, "symbolic_k": 0}
        self.assertEqual(sb.classify_ttla("symbolic", 0, j)[0], "safe")

    def test_symbolic_bounded_is_inconclusive_and_dnq_on_safe_spec(self):
        j = {"status": "ok", "symbolic_proved": False, "symbolic_k": 32}
        v, _ = sb.classify_ttla("symbolic", 0, j)
        self.assertEqual(v, "bounded")
        ok, reason = sb.parity_4a("safe", v)
        self.assertFalse(ok)
        self.assertIn("inconclusive", reason)
        self.assertFalse(sb.parity_4a("violated", v)[0])

    def test_violation_found(self):
        v, _ = sb.classify_ttla("symbolic", 12, {"status": "invariant"})
        self.assertEqual(v, "violated")
        self.assertTrue(sb.parity_4a("violated", v)[0])
        self.assertFalse(sb.parity_4a("safe", v)[0])

    def test_prove_outcomes(self):
        self.assertEqual(sb.classify_ttla("prove", 0, {"proved": True})[0], "safe")
        self.assertEqual(sb.classify_ttla("prove", 12, {"proved": False, "triage": "x"})[0], "cti")
        self.assertFalse(sb.parity_4a("safe", "cti")[0])

    def test_ic3_missing_solver_is_error_not_safe(self):
        v, _ = sb.classify_ttla("ic3", 255, {"status": "runtime_error"})
        self.assertEqual(v, "error")

    def test_timeout(self):
        self.assertEqual(sb.classify_ttla("explicit", None, {}, timed_out=True)[0], "timeout")

    def test_apalache_exit_codes(self):
        self.assertEqual(sb.classify_apalache([0, 0, 0]), "safe")
        self.assertEqual(sb.classify_apalache([0, 12]), "violated")
        self.assertEqual(sb.classify_apalache([120]), "error")
        self.assertEqual(sb.classify_apalache([None]), "timeout")

    def test_reduction_and_cache_parity_vs_oracle(self):
        self.assertTrue(sb.parity_rc(12, 12, 12)[0])
        self.assertFalse(sb.parity_rc(12, 12, 0)[0])        # stale `ok` from --cache
        self.assertFalse(sb.parity_rc(11, 12, 11)[0])       # disagrees with unreduced oracle
        self.assertFalse(sb.parity_rc(0, 0, None)[0])

    def test_missing_tools_reported_not_installed(self):
        tools = sb.detect_tools(path_env="/nonexistent")
        self.assertEqual(set(tools), {"rIC3", "bitwuzla", "pono", "apalache-mc"})
        self.assertTrue(all(v == "not installed" for v in tools.values()))

    def test_render_and_dnq_listing(self):
        entry = {
            "timestamp_utc": "2026-12-09T00:00:00Z", "tag": "t", "git_sha": "abc", "ttla_version": "ttla 0.10.0",
            "rounds": 1, "workers": 1, "hardware": {"label": "2-vCPU Boat small"}, "tools": {"rIC3": "not installed"},
            "bucket4a": [
                {"case": "SymSafe", "expect": "safe", "checker": "ttla", "engine": "symbolic", "oracle": False,
                 "verdict": "bounded", "qualified": False, "reason": "inconclusive: bounded", "ms": 1.0, "detail": ""},
                {"case": "SymSafe", "expect": "safe", "checker": "ttla", "engine": "ic3:rIC3", "oracle": False,
                 "verdict": "not installed", "qualified": None, "reason": "", "ms": None, "detail": ""},
            ],
            "bucket4b": [{"case": "PorBug", "mode": "por", "expect_rc": 12, "rc": 0, "oracle_rc": 12, "qualified": False,
                          "reason": "rc=0 != expected 12", "ms": 1.0, "oracle_ms": 2.0, "distinct": 49,
                          "reduction": 27.88, "active": True, "fallback": None}],
            "bucket2b": [{"case": "CacheEdit", "step": "edit-violate", "expect_rc": 12, "rc": 0, "qualified": False,
                          "reason": "rc=0 != expected 12", "ms": 1.0, "uncached_ms": 2.0, "speedup": 2.0, "distinct": 1}],
        }
        md = sb.render([entry])
        self.assertIn("2-vCPU Boat small", md)
        self.assertIn("**Did Not Qualify — Bucket 4A:**", md)
        self.assertIn("**Did Not Qualify — Bucket 4B:**", md)
        self.assertIn("**Did Not Qualify — Bucket 2B:**", md)
        self.assertIn("| 0/1 | 0/1 | 0/1 |", md)
        self.assertEqual(len(sb.ttla_failures(entry)), 3)

    def test_fixtures_present(self):
        for case in sb.CASES_4A + sb.CASES_2B:
            self.assertTrue((sb.EXAMPLES / case["tla"]).exists(), case["tla"])
            self.assertTrue((sb.EXAMPLES / case["cfg"]).exists(), case["cfg"])
        for _n, tla, cfg, _rc in sb.CASES_4B:
            self.assertTrue((sb.EXAMPLES / tla).exists(), tla)
            self.assertTrue((sb.EXAMPLES / cfg).exists(), cfg)
        src = (sb.EXAMPLES / sb.CASES_2B[0]["tla"]).read_text()
        self.assertEqual(len(sb.CASES_2B[0]["inv_line"].findall(src)), 1)


if __name__ == "__main__":
    unittest.main()
