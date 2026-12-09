#!/usr/bin/env python3
"""Differential & conformance corpus harness for tiger-tla (Python 3 stdlib only).

Runs tiger-tla (and optionally Java TLC) across local and official TLA+ Foundation
test suites, cleanly distinguishing true crashes/panics from expected TLC exit codes
(0, 10, 11, 12, 13, 14, 75, 76, 77, 150, 151, 255).

Suites supported via --suite:
  - all (all available suites under --corpus-dir)
  - pairs180 (spock/specs/pairs.json + Examples)
  - model-checker-hardening (tlaplus/model-checker-hardening conformance & findings)
  - validation-test-suite (tlaplus/ValidationTestSuite testgen / .tla+.cfg specs)
  - tlaplus-standard (tlaplus/tlaplus-standard syntax/semantics/semantic_errors)
  - apalache (if present under --corpus-dir)
  - ccf (if present under --corpus-dir)
  - watchlist (curated high-signal specs from Examples / watchlist.json)
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import dataclasses
from dataclasses import dataclass, field
import glob
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

# Expected TLC / tiger-tla exit codes (never treated as crashes/panics).
TLC_EXPECTED_EXIT_CODES = frozenset({0, 10, 11, 12, 13, 14, 75, 76, 77, 150, 151, 255})
MODEL_CHECK_VERDICT_CODES = frozenset({0, 10, 11, 12, 13, 14, 77})
EVAL_ERROR_CODES = frozenset({75, 76, 255})

CRASH_MARKERS = (
    "panic:",
    "reached unreachable",
    "segmentation fault",
    "illegal instruction",
    "floating point exception",
    "bus error",
    "addresssanitizer",
    "undefinedbehaviorsanitizer",
    "aborted (core dumped)",
)

ALL_SUITES = (
    "pairs180",
    "model-checker-hardening",
    "validation-test-suite",
    "tlaplus-standard",
    "apalache",
    "ccf",
    "watchlist",
)

WATCHLIST_NAMES = (
    "DieHard",
    "TwoPhase",
    "PaxosCommit",
    "EWD840",
    "Peterson",
    "MCBakery",
    "MCLamportMutex",
    "MCChangRoberts",
    "DiningPhilosophers",
    "SimpleAllocator",
    "MCPaxos",
    "MultiPaxos_MC",
    "GameOfLife",
    "MissionariesAndCannibals",
)


@dataclass
class RunOutcome:
    rc: int | None = None
    timed_out: bool = False
    panicked: bool = False
    panic_reason: str = ""
    status: str = ""
    generated: int | None = None
    distinct: int | None = None
    depth: int | None = None
    initial_violation: bool = False
    message: str = ""
    elapsed_ms: float = 0.0
    stdout_tail: str = ""
    stderr_tail: str = ""


@dataclass
class TestCase:
    suite: str
    case_id: str
    mode: str  # "diff" | "parse_syntax" | "parse_semantics" | "parse_semantic_error"
    tla_path: str | None = None
    cfg_path: str | None = None
    tla_text: str | None = None
    cfg_text: str | None = None
    module_name: str = "Spec"
    extra_args: list[str] = field(default_factory=list)
    search_paths: list[str] = field(default_factory=list)
    expect_error: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaseResult:
    suite: str
    case_id: str
    bucket: str  # EXACT_MATCH | PANIC | VERDICT_MISMATCH | COUNT_MISMATCH | ERRORS
    sub_bucket: str
    detail: str
    tiger: dict[str, Any]
    tlc: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def decode_bytes(raw: bytes | None) -> str:
    if not raw:
        return ""
    return raw.decode("utf-8", errors="replace")


def detect_crash_or_panic(rc: int | None, stdout: str, stderr: str) -> tuple[bool, str]:
    """Distinguish true crashes/panics cleanly from expected TLC exit codes."""
    if rc is not None:
        if rc < 0:
            return True, f"terminated by signal {-rc}"
        if rc in (134, 136, 139):
            return True, f"crash exit code {rc}"
    combined_lower = (stdout + "\n" + stderr).lower()
    for marker in CRASH_MARKERS:
        if marker in combined_lower:
            return True, f"output matched crash marker {marker!r}"
    return False, ""


def rc_to_verdict_label(rc: int | None) -> str:
    mapping = {
        0: "ok",
        10: "assumption",
        11: "deadlock",
        12: "invariant",
        13: "property",
        14: "assertion",
        75: "eval_nested_error",
        76: "eval_invariant_error",
        77: "tautology",
        150: "parse_error",
        151: "config_error",
        255: "runtime_error",
    }
    if rc is None:
        return "timeout"
    return mapping.get(rc, f"exit_{rc}")


def parse_tiger_json(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def parse_tlc_output(stdout: str, stderr: str) -> tuple[int | None, int | None, int | None, bool, str]:
    generated: int | None = None
    distinct: int | None = None
    depth: int | None = None
    initial_violation = False
    first_err = ""
    combined = stdout + "\n" + stderr
    for line in combined.splitlines():
        s = line.strip()
        if not first_err and (s.startswith("Error:") or "Semantic errors:" in s or "Lexical error" in s):
            first_err = s[:240]
        if "is violated by the initial state" in s:
            initial_violation = True
        m_cnt = re.search(r"(\d+)\s+states generated,\s+(\d+)\s+distinct states found", s)
        if m_cnt:
            generated = int(m_cnt.group(1))
            distinct = int(m_cnt.group(2))
        m_dep = re.search(r"The depth of the complete state graph search is\s+(\d+)\.", s)
        if m_dep:
            depth = int(m_dep.group(1))
    return generated, distinct, depth, initial_violation, first_err


def run_tiger(
    tiger_bin: str,
    tla_path: str,
    cfg_path: str | None,
    workers: int,
    extra_args: list[str],
    search_paths: list[str],
    timeout_s: float,
    cwd: str,
) -> RunOutcome:
    cmd = [tiger_bin, "-workers", str(workers), "-json"]
    if search_paths:
        abs_paths = [
            p if os.path.isabs(p) else os.path.abspath(os.path.join(cwd, p))
            for p in search_paths
        ]
        cmd.append(f"-DTLA-Library={os.pathsep.join(abs_paths)}")
    if cfg_path is not None:
        cmd.extend(["-config", cfg_path])
    for arg in extra_args:
        if arg in ("-deadlock",):
            cmd.append(arg)
    cmd.append(tla_path)

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            check=False,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        stdout = decode_bytes(proc.stdout)
        stderr = decode_bytes(proc.stderr)
        panicked, panic_reason = detect_crash_or_panic(proc.returncode, stdout, stderr)
        obj = parse_tiger_json(stdout)
        out = RunOutcome(
            rc=proc.returncode,
            panicked=panicked,
            panic_reason=panic_reason,
            status=str(obj.get("status", "")) if obj else rc_to_verdict_label(proc.returncode),
            generated=obj.get("generated") if obj and isinstance(obj.get("generated"), int) else None,
            distinct=obj.get("distinct") if obj and isinstance(obj.get("distinct"), int) else None,
            depth=obj.get("depth") if obj and isinstance(obj.get("depth"), int) else None,
            message=str(obj.get("message", ""))[:240] if obj and obj.get("message") else "",
            elapsed_ms=round(elapsed_ms, 2),
            stdout_tail=stdout[-300:],
            stderr_tail=stderr[-300:],
        )
        if not out.message and stderr.strip():
            out.message = stderr.strip().splitlines()[0][:240]
        return out
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        stdout = decode_bytes(exc.stdout if isinstance(exc.stdout, bytes) else None)
        stderr = decode_bytes(exc.stderr if isinstance(exc.stderr, bytes) else None)
        return RunOutcome(
            rc=None,
            timed_out=True,
            status="timeout",
            message=f"timed out after {timeout_s}s",
            elapsed_ms=round(elapsed_ms, 2),
            stdout_tail=stdout[-300:],
            stderr_tail=stderr[-300:],
        )


def run_tlc(
    tlc_cp: str,
    tla_path: str,
    cfg_path: str | None,
    workers: int,
    extra_args: list[str],
    search_paths: list[str],
    timeout_s: float,
    cwd: str,
) -> RunOutcome:
    with tempfile.TemporaryDirectory(prefix="tlc_meta_") as meta_dir:
        cmd = ["java", "-XX:+UseParallelGC", "-Dtlc2.tool.impl.Tool.cdot=true"]
        if search_paths:
            abs_paths = [
                p if os.path.isabs(p) else os.path.abspath(os.path.join(cwd, p))
                for p in search_paths
            ]
            cmd.append(f"-DTLA-Library={os.pathsep.join(abs_paths)}")
        cmd.extend(["-cp", tlc_cp, "tlc2.TLC", "-workers", str(workers), "-cleanup", "-noGenerateSpecTE"])
        cmd.extend(["-metadir", meta_dir])
        if cfg_path is not None:
            cmd.extend(["-config", cfg_path])
        for arg in extra_args:
            if arg in ("-deadlock",):
                cmd.append(arg)
        cmd.append(tla_path)

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_s,
                check=False,
            )
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            stdout = decode_bytes(proc.stdout)
            stderr = decode_bytes(proc.stderr)
            gen, dist, dep, init_viol, err_msg = parse_tlc_output(stdout, stderr)
            panicked, panic_reason = detect_crash_or_panic(proc.returncode, stdout, stderr)
            return RunOutcome(
                rc=proc.returncode,
                panicked=panicked,
                panic_reason=panic_reason,
                status=rc_to_verdict_label(proc.returncode),
                generated=gen,
                distinct=dist,
                depth=dep,
                initial_violation=init_viol,
                message=err_msg,
                elapsed_ms=round(elapsed_ms, 2),
                stdout_tail=stdout[-300:],
                stderr_tail=stderr[-300:],
            )
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            stdout = decode_bytes(exc.stdout if isinstance(exc.stdout, bytes) else None)
            stderr = decode_bytes(exc.stderr if isinstance(exc.stderr, bytes) else None)
            return RunOutcome(
                rc=None,
                timed_out=True,
                status="timeout",
                message=f"timed out after {timeout_s}s",
                elapsed_ms=round(elapsed_ms, 2),
                stdout_tail=stdout[-300:],
                stderr_tail=stderr[-300:],
            )


def classify_diff(tc: TestCase, tiger: RunOutcome, tlc: RunOutcome | None) -> tuple[str, str, str]:
    if tiger.panicked:
        return "PANIC", "tiger_panic", f"tiger panicked: {tiger.panic_reason} (rc={tiger.rc})"
    if tiger.timed_out:
        return "ERRORS", "tiger_timeout", tiger.message

    if tlc is None:
        if tiger.rc in MODEL_CHECK_VERDICT_CODES:
            return "EXACT_MATCH", f"tiger_only_{tiger.status}", f"tiger rc={tiger.rc} distinct={tiger.distinct}"
        return "ERRORS", f"tiger_rc_{tiger.rc}", tiger.message or f"tiger rc={tiger.rc}"

    if tlc.timed_out:
        return "ERRORS", "tlc_timeout", tlc.message
    if tlc.panicked:
        return "ERRORS", "tlc_crash", f"tlc crashed: {tlc.panic_reason}"

    t_rc = tiger.rc
    j_rc = tlc.rc

    # Both completed with a normal model-checking verdict (ok/assumption/deadlock/inv/prop/assert/taut)
    if t_rc in MODEL_CHECK_VERDICT_CODES and j_rc in MODEL_CHECK_VERDICT_CODES:
        if t_rc != j_rc:
            return (
                "VERDICT_MISMATCH",
                f"tiger_{t_rc}_vs_tlc_{j_rc}",
                f"tiger rc={t_rc} ({tiger.status}) vs tlc rc={j_rc} ({tlc.status})",
            )
        # Same verdict! Compare state counts where defined.
        if j_rc in (0, 13):
            if tlc.distinct is not None and tiger.distinct is not None and tiger.distinct != tlc.distinct:
                return (
                    "COUNT_MISMATCH",
                    "distinct_mismatch",
                    f"rc={t_rc} distinct tiger={tiger.distinct} vs tlc={tlc.distinct} "
                    f"(gen {tiger.generated} vs {tlc.generated})",
                )
            if j_rc == 0 and tlc.generated is not None and tiger.generated is not None:
                if tiger.generated != tlc.generated:
                    return (
                        "COUNT_MISMATCH",
                        "generated_mismatch",
                        f"rc=0 distinct={tiger.distinct} matched, generated tiger={tiger.generated} vs tlc={tlc.generated}",
                    )
            return "EXACT_MATCH", f"exact_{rc_to_verdict_label(j_rc)}", f"rc={t_rc} distinct={tiger.distinct} gen={tiger.generated}"

        if j_rc in (11, 12):
            if tlc.initial_violation:
                return "EXACT_MATCH", f"exact_init_{rc_to_verdict_label(j_rc)}", f"rc={t_rc} initial violation"
            if tlc.distinct is not None and tiger.distinct is not None and tiger.distinct != tlc.distinct:
                # For early-stop violations (deadlock/inv), distinct counts can differ if search order differs,
                # or match exactly on deterministic single-worker runs. Report COUNT_MISMATCH cleanly for transparency.
                return (
                    "COUNT_MISMATCH",
                    f"early_stop_count_{rc_to_verdict_label(j_rc)}",
                    f"rc={t_rc} distinct tiger={tiger.distinct} vs tlc={tlc.distinct} "
                    f"(depth {tiger.depth} vs {tlc.depth})",
                )
            return "EXACT_MATCH", f"exact_{rc_to_verdict_label(j_rc)}", f"rc={t_rc} distinct={tiger.distinct}"

        return "EXACT_MATCH", f"exact_{rc_to_verdict_label(j_rc)}", f"rc={t_rc}"

    # Both produced runtime/evaluation errors (75/76/255)
    if t_rc in EVAL_ERROR_CODES and j_rc in EVAL_ERROR_CODES:
        sub = "exact_eval_error_rc" if t_rc == j_rc else f"both_eval_error_{t_rc}_vs_{j_rc}"
        return "EXACT_MATCH", sub, f"both eval error: tiger rc={t_rc} vs tlc rc={j_rc}"

    # Both produced parse/semantic errors (150) or config errors (151)
    if t_rc == j_rc and t_rc in (150, 151):
        return "EXACT_MATCH", f"exact_error_{t_rc}", f"both exited {t_rc}"

    # Both errored, different error classes (e.g., 150 vs 75/255)
    if t_rc not in MODEL_CHECK_VERDICT_CODES and j_rc not in MODEL_CHECK_VERDICT_CODES:
        return (
            "ERRORS",
            f"both_error_diff_rc_{t_rc}_vs_{j_rc}",
            f"tiger rc={t_rc} ({tiger.message[:80]}) vs tlc rc={j_rc} ({tlc.message[:80]})",
        )

    # One succeeded with a model-check verdict while the other returned an error
    if j_rc in MODEL_CHECK_VERDICT_CODES and t_rc not in MODEL_CHECK_VERDICT_CODES:
        return (
            "ERRORS",
            f"tiger_error_{t_rc}_on_tlc_{j_rc}",
            f"tiger rc={t_rc} ({tiger.message[:100]}) vs tlc rc={j_rc} (distinct={tlc.distinct})",
        )

    return (
        "ERRORS",
        f"tlc_error_{j_rc}_on_tiger_{t_rc}",
        f"tiger rc={t_rc} (distinct={tiger.distinct}) vs tlc rc={j_rc} ({tlc.message[:100]})",
    )


def classify_standard(tc: TestCase, tiger: RunOutcome) -> tuple[str, str, str]:
    if tiger.panicked:
        return "PANIC", "tiger_panic", f"tiger panicked: {tiger.panic_reason} (rc={tiger.rc})"
    if tiger.timed_out:
        return "ERRORS", "tiger_timeout", tiger.message

    if tc.mode == "parse_syntax":
        # Running without a .cfg: rc==151 means lex+parse+module-load succeeded and stopped at missing .cfg.
        # rc==150 with "Could not find module" means syntax parsed cleanly, only dummy EXTENDS wasn't on disk.
        parsed_ok = tiger.rc in (0, 151) or (
            tiger.rc == 150
            and (
                "Cannot find source file for module" in tiger.message
                or "Could not find module" in tiger.message
            )
        )
        if tc.expect_error:
            if not parsed_ok and tiger.rc == 150:
                return "EXACT_MATCH", "syntax_error_rejected", tiger.message[:120]
            return "VERDICT_MISMATCH", "syntax_error_accepted", f"expected parse error, got rc={tiger.rc}"
        if parsed_ok:
            sub = "syntax_parsed_ok" if tiger.rc == 151 else "syntax_parsed_missing_ext"
            return "EXACT_MATCH", sub, f"rc={tiger.rc}"
        return "ERRORS", f"syntax_parse_failed_rc_{tiger.rc}", tiger.message[:140]

    if tc.mode == "parse_semantics":
        parsed_ok = tiger.rc in (0, 151)
        if parsed_ok:
            return "EXACT_MATCH", "semantics_loaded_ok", f"rc={tiger.rc}"
        return "ERRORS", f"semantics_load_failed_rc_{tiger.rc}", tiger.message[:140]

    if tc.mode == "parse_semantic_error":
        # Run with empty cfg so semantic/loader pass runs.
        if tiger.rc == 150:
            return "EXACT_MATCH", "semantic_error_rejected", tiger.message[:120]
        return (
            "VERDICT_MISMATCH",
            f"semantic_error_not_rejected_rc_{tiger.rc}",
            f"expected semantic error (150), got rc={tiger.rc} ({tiger.status})",
        )

    return "ERRORS", "unknown_mode", f"unknown mode {tc.mode}"


def execute_case(
    tc: TestCase,
    tiger_bin: str,
    tlc_cp: str | None,
    workers: int,
    timeout_s: float,
    tlc_timeout_s: float,
) -> CaseResult:
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        tla_path = tc.tla_path
        cfg_path = tc.cfg_path
        if tc.tla_text is not None:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="corpus_case_")
            work = tmp_ctx.name
            tla_path = os.path.join(work, f"{tc.module_name}.tla")
            with open(tla_path, "w", encoding="utf-8") as fh:
                fh.write(tc.tla_text)
            if tc.cfg_text is not None:
                cfg_path = os.path.join(work, f"{tc.module_name}.cfg")
                with open(cfg_path, "w", encoding="utf-8") as fh:
                    fh.write(tc.cfg_text)
        elif tc.cfg_text is not None:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="corpus_cfg_")
            cfg_path = os.path.join(tmp_ctx.name, "Empty.cfg")
            with open(cfg_path, "w", encoding="utf-8") as fh:
                fh.write(tc.cfg_text)

        assert tla_path is not None
        cwd = os.path.dirname(os.path.abspath(tla_path))
        tiger_out = run_tiger(
            tiger_bin=tiger_bin,
            tla_path=os.path.abspath(tla_path),
            cfg_path=os.path.abspath(cfg_path) if cfg_path else None,
            workers=workers,
            extra_args=tc.extra_args,
            search_paths=tc.search_paths,
            timeout_s=timeout_s,
            cwd=cwd,
        )

        tlc_out: RunOutcome | None = None
        if tc.mode == "diff":
            if tlc_cp and cfg_path is not None:
                tlc_out = run_tlc(
                    tlc_cp=tlc_cp,
                    tla_path=os.path.abspath(tla_path),
                    cfg_path=os.path.abspath(cfg_path),
                    workers=workers,
                    extra_args=tc.extra_args,
                    search_paths=tc.search_paths,
                    timeout_s=tlc_timeout_s,
                    cwd=cwd,
                )
            bucket, sub_bucket, detail = classify_diff(tc, tiger_out, tlc_out)
        else:
            bucket, sub_bucket, detail = classify_standard(tc, tiger_out)

        return CaseResult(
            suite=tc.suite,
            case_id=tc.case_id,
            bucket=bucket,
            sub_bucket=sub_bucket,
            detail=detail,
            tiger=dataclasses.asdict(tiger_out),
            tlc=dataclasses.asdict(tlc_out) if tlc_out is not None else None,
            metadata=tc.metadata,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# ==================================================================== Suite discovery


def extract_module_name(tla_text: str, fallback: str = "Spec") -> str:
    m = re.search(r"-{4,}\s*MODULE\s+([A-Za-z0-9_]+)\s*-{4,}", tla_text)
    if m:
        return m.group(1)
    m2 = re.search(r"\bMODULE\s+([A-Za-z0-9_]+)\b", tla_text)
    return m2.group(1) if m2 else fallback


def synthesize_mch_cfg(tla_text: str, surrounding_md: str) -> str:
    lines: list[str] = []
    has_init = bool(re.search(r"(?m)^\s*Init\s*==", tla_text))
    has_next = bool(re.search(r"(?m)^\s*Next\s*==", tla_text))
    has_spec = bool(re.search(r"(?m)^\s*Spec\s*==", tla_text))
    has_inv = bool(re.search(r"(?m)^\s*Inv\s*==", tla_text))
    has_prop = bool(re.search(r"(?m)^\s*Prop\s*==", tla_text))
    has_bound = bool(re.search(r"(?m)^\s*Bound\s*==", tla_text))

    # Detect explicit CONSTANTS declarations and assign small defaults if not specified
    const_decls = re.findall(r"(?m)^\s*CONSTANTS?\s+([A-Za-z0-9_,\s]+)", tla_text)
    for decl in const_decls:
        for name in re.split(r"[\s,]+", decl.strip()):
            if name and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
                # Look for assignment in markdown like `N = 3` or `CONSTANT N = ...`
                m_val = re.search(rf"\b{re.escape(name)}\s*=\s*(\{{[^}}]+\}}|[0-9]+|TRUE|FALSE)", surrounding_md)
                if m_val:
                    lines.append(f"CONSTANT {name} = {m_val.group(1)}")

    if has_spec and (has_prop or not (has_init and has_next)):
        lines.append("SPECIFICATION Spec")
    else:
        if has_init:
            lines.append("INIT Init")
        if has_next:
            lines.append("NEXT Next")
    if has_inv:
        lines.append("INVARIANT Inv")
    if has_prop:
        lines.append("PROPERTY Prop")
    if has_bound:
        lines.append("CONSTRAINT Bound")
    if not lines:
        lines.append("CHECK_DEADLOCK FALSE")
    return "\n".join(lines) + "\n"


def discover_model_checker_hardening(corpus_dir: str) -> list[TestCase]:
    root = os.path.join(corpus_dir, "model-checker-hardening")
    if not os.path.isdir(root):
        return []
    cases: list[TestCase] = []
    fence_re = re.compile(r"```([A-Za-z0-9_-]*)\n(.*?)```", re.S)

    for subdir in ("conformance", "findings"):
        sub_path = os.path.join(root, subdir)
        if not os.path.isdir(sub_path):
            continue
        for md_path in sorted(glob.glob(os.path.join(sub_path, "**", "*.md"), recursive=True)):
            if os.path.basename(md_path).lower() == "readme.md":
                continue
            rel = os.path.relpath(md_path, root)
            text = open(md_path, "rb").read().decode("utf-8", errors="replace")
            blocks = list(fence_re.finditer(text))
            mod_idx = 0
            for idx, m in enumerate(blocks):
                lang = m.group(1).strip().lower()
                body = m.group(2)
                if "MODULE " not in body:
                    continue
                if lang not in ("tla", "tlaplus", "") and "---- MODULE " not in body:
                    continue
                mod_name = extract_module_name(body, f"MCH_{mod_idx}")
                # Check if next fenced block is an explicit cfg block
                cfg_text: str | None = None
                if idx + 1 < len(blocks):
                    n_lang = blocks[idx + 1].group(1).strip().lower()
                    n_body = blocks[idx + 1].group(2)
                    if n_lang in ("cfg", "config") or (
                        n_lang in ("", "text", "tlc")
                        and re.search(r"(?m)^(INIT|SPECIFICATION|INVARIANT|PROPERTY|CONSTANT)\s+", n_body)
                        and "MODULE " not in n_body
                        and "Error:" not in n_body
                    ):
                        cfg_text = n_body.strip() + "\n"
                if cfg_text is None:
                    cfg_text = synthesize_mch_cfg(body, text)
                extra: list[str] = []
                if "--no-deadlock" in text or "-deadlock" in text:
                    extra.append("-deadlock")
                cid = f"{rel}#{mod_idx}:{mod_name}"
                cases.append(
                    TestCase(
                        suite="model-checker-hardening",
                        case_id=cid,
                        mode="diff",
                        tla_text=body.strip() + "\n",
                        cfg_text=cfg_text,
                        module_name=mod_name,
                        extra_args=extra,
                        metadata={"source": rel, "section": subdir, "explicit_cfg": cfg_text is not None},
                    )
                )
                mod_idx += 1

    # Also include standalone .tla files in libraries/ and findings/ (parse/load check)
    for tla_path in sorted(glob.glob(os.path.join(root, "**", "*.tla"), recursive=True)):
        rel = os.path.relpath(tla_path, root)
        sib_cfg = os.path.splitext(tla_path)[0] + ".cfg"
        if os.path.isfile(sib_cfg):
            cases.append(
                TestCase(
                    suite="model-checker-hardening",
                    case_id=rel,
                    mode="diff",
                    tla_path=tla_path,
                    cfg_path=sib_cfg,
                    metadata={"source": rel, "section": "standalone"},
                )
            )
        else:
            cases.append(
                TestCase(
                    suite="model-checker-hardening",
                    case_id=rel,
                    mode="parse_semantics",
                    tla_path=tla_path,
                    metadata={"source": rel, "section": "standalone_tla"},
                )
            )
    return cases


def discover_pairs180(corpus_dir: str) -> list[TestCase]:
    pairs_json = os.path.join(corpus_dir, "spock", "specs", "pairs.json")
    examples_dir = os.path.join(corpus_dir, "Examples")
    if not os.path.isfile(pairs_json) or not os.path.isdir(examples_dir):
        return []
    entries = json.loads(open(pairs_json, "rb").read().decode("utf-8", errors="replace"))
    cases: list[TestCase] = []
    for i, item in enumerate(entries):
        tla_rel = item.get("tla")
        cfg_rel = item.get("cfg")
        if not tla_rel or not cfg_rel:
            continue
        tla_path = os.path.join(examples_dir, tla_rel)
        cfg_path = os.path.join(examples_dir, cfg_rel)
        if not (os.path.isfile(tla_path) and os.path.isfile(cfg_path)):
            continue
        cid = f"{i:03d}:{item.get('model', Path(tla_rel).stem)}:{tla_rel}"
        cases.append(
            TestCase(
                suite="pairs180",
                case_id=cid,
                mode="diff",
                tla_path=tla_path,
                cfg_path=cfg_path,
                metadata={"model": item.get("model", ""), "tla": tla_rel, "cfg": cfg_rel},
            )
        )
    return cases


def discover_watchlist(corpus_dir: str) -> list[TestCase]:
    # Prefer explicit watchlist.json if present; otherwise curate high-signal pairs from pairs180.
    wl_json = os.path.join(corpus_dir, "watchlist.json")
    if os.path.isfile(wl_json):
        entries = json.loads(open(wl_json, "rb").read().decode("utf-8", errors="replace"))
        cases: list[TestCase] = []
        for idx, item in enumerate(entries):
            tla = item.get("tla", "")
            cfg = item.get("cfg", "")
            tla_p = tla if os.path.isabs(tla) else os.path.join(corpus_dir, tla)
            cfg_p = cfg if os.path.isabs(cfg) else os.path.join(corpus_dir, cfg)
            if os.path.isfile(tla_p) and os.path.isfile(cfg_p):
                cases.append(
                    TestCase(
                        suite="watchlist",
                        case_id=item.get("name", f"watch_{idx}"),
                        mode="diff",
                        tla_path=tla_p,
                        cfg_path=cfg_p,
                    )
                )
        return cases

    pairs = discover_pairs180(corpus_dir)
    selected: list[TestCase] = []
    for tc in pairs:
        stem = Path(tc.tla_path or "").stem
        if stem in WATCHLIST_NAMES:
            selected.append(
                TestCase(
                    suite="watchlist",
                    case_id=tc.case_id,
                    mode="diff",
                    tla_path=tc.tla_path,
                    cfg_path=tc.cfg_path,
                    metadata=tc.metadata,
                )
            )
    return selected


def discover_vts(
    corpus_dir: str,
    vts_dir: str | None,
    vts_limit: int,
    vts_all: bool,
    temp_dirs_out: list[tempfile.TemporaryDirectory[str]],
) -> list[TestCase]:
    vts_repo = os.path.join(corpus_dir, "ValidationTestSuite")
    spec_root: str | None = None

    candidates = []
    if vts_dir:
        candidates.append(os.path.join(vts_dir, "specification"))
        candidates.append(vts_dir)
    candidates.append(os.path.join(vts_repo, "specification"))

    for c in candidates:
        if os.path.isfile(os.path.join(c, "specification.json")):
            spec_root = c
            break

    if spec_root is None and os.path.isdir(os.path.join(vts_repo, "testgen")):
        tmp = tempfile.TemporaryDirectory(prefix="vts_gen_")
        temp_dirs_out.append(tmp)
        gen_cmd = [
            sys.executable,
            "-m",
            "testgen",
            "-o",
            tmp.name,
            "-s",
            "--no-anomalous",
            "--reduced-workers",
        ]
        proc = subprocess.run(
            gen_cmd,
            cwd=vts_repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        cand = os.path.join(tmp.name, "specification")
        if proc.returncode == 0 and os.path.isfile(os.path.join(cand, "specification.json")):
            spec_root = cand
        else:
            err_msg = decode_bytes(proc.stderr)[-300:]
            sys.stderr.write(f"[warn] ValidationTestSuite testgen failed (rc={proc.returncode}): {err_msg}\n")

    if spec_root is None:
        # Fallback: scan any raw .tla/.cfg pairs in ValidationTestSuite
        return discover_tla_cfg_dir(vts_repo, "validation-test-suite")

    spec_json = json.loads(
        open(os.path.join(spec_root, "specification.json"), "rb").read().decode("utf-8", errors="replace")
    )
    tcs = spec_json.get("testcases", {})

    # Deduplicate by tlc.id while tracking symmetry & feature coverage
    unique_models: dict[str, tuple[dict[str, Any], dict[str, Any], str]] = {}
    for tc_id, entry in sorted(tcs.items()):
        if entry.get("type") == "skipped":
            continue
        tlc_obj = entry.get("tlc")
        if not isinstance(tlc_obj, dict):
            continue
        mid = tlc_obj.get("id", tc_id)
        if mid not in unique_models:
            unique_models[mid] = (entry.get("desc", {}), tlc_obj, entry.get("path", tc_id))

    selected_mids: list[str] = []
    seen_mids: set[str] = set()

    if vts_all:
        selected_mids = list(unique_models.keys())
    else:
        # 1. Include ALL unique symmetry test cases
        for mid, (desc, tlc_obj, rel_path) in unique_models.items():
            if "symmetry" in rel_path or desc.get("symmetry"):
                selected_mids.append(mid)
                seen_mids.add(mid)

        # 2. Cover 100% of unique case_features (prefer both check_deadlock=True and False,
        #    and avoid ExtendsInDifferentFolder for the first slot unless that IS the feature)
        by_case_feat: dict[str, list[str]] = collections.defaultdict(list)
        by_plug_feat: dict[str, list[str]] = collections.defaultdict(list)
        for mid, (desc, _tlc_obj, _rel_path) in unique_models.items():
            cf = desc.get("case_feature")
            pf = desc.get("plug_feature")
            if cf:
                by_case_feat[cf].append(mid)
            if pf:
                by_plug_feat[pf].append(mid)

        for cf in sorted(by_case_feat.keys()):
            picked_dl: set[bool] = set()
            # Sort candidates so simple plug features without extra search_paths come first
            cands = sorted(
                by_case_feat[cf],
                key=lambda m: (
                    len(unique_models[m][1].get("search_paths", [])),
                    str(unique_models[m][0].get("plug_feature", "")),
                    m,
                ),
            )
            for mid in cands:
                if mid in seen_mids:
                    continue
                dl = bool(unique_models[mid][0].get("check_deadlock", True))
                if dl not in picked_dl:
                    selected_mids.append(mid)
                    seen_mids.add(mid)
                    picked_dl.add(dl)
                    if len(picked_dl) >= 2:
                        break

        # 3. Cover every plug_feature not yet covered as a case_feature
        for pf in sorted(by_plug_feat.keys()):
            if pf in by_case_feat:
                continue
            for mid in sorted(by_plug_feat[pf]):
                if mid not in seen_mids:
                    selected_mids.append(mid)
                    seen_mids.add(mid)
                    break

        if vts_limit > 0 and len(selected_mids) > vts_limit:
            selected_mids = selected_mids[:vts_limit]

    cases: list[TestCase] = []
    for mid in selected_mids:
        desc, tlc_obj, _rel_path = unique_models[mid]
        rel_dir = tlc_obj.get("path", "")
        model_dir = os.path.join(spec_root, rel_dir)
        main_mod = tlc_obj.get("main_module", "TLC_M0")
        cfg_file = tlc_obj.get("cfg", {}).get("file", f"{main_mod}.cfg")
        tla_path = os.path.join(model_dir, f"{main_mod}.tla")
        cfg_path = os.path.join(model_dir, cfg_file)
        if not (os.path.isfile(tla_path) and os.path.isfile(cfg_path)):
            continue
        cmd_opts = [str(x) for x in tlc_obj.get("cmd_options", [])]
        extra = [x for x in cmd_opts if x == "-deadlock"]
        search_paths = [str(x) for x in tlc_obj.get("search_paths", [])]
        cases.append(
            TestCase(
                suite="validation-test-suite",
                case_id=rel_dir or mid,
                mode="diff",
                tla_path=tla_path,
                cfg_path=cfg_path,
                extra_args=extra,
                search_paths=search_paths,
                metadata={
                    "case_feature": desc.get("case_feature", "symmetry"),
                    "plug_feature": desc.get("plug_feature", ""),
                    "check_deadlock": desc.get("check_deadlock"),
                    "has_search_paths": bool(search_paths),
                },
            )
        )
    return cases


def parse_treesitter_corpus_file(path: str, rel: str) -> list[TestCase]:
    lines = open(path, "rb").read().decode("utf-8", errors="replace").splitlines()
    cases: list[TestCase] = []
    i = 0
    idx = 0
    while i < len(lines):
        m = re.match(r"^(={3,})(\|\|\|)$", lines[i])
        if m:
            suffix = m.group(2)
            i += 1
            header_lines: list[str] = []
            while i < len(lines) and not re.match(r"^={3,}\|\|\|$", lines[i]):
                header_lines.append(lines[i])
                i += 1
            i += 1  # consume closing ===|||
            src_lines: list[str] = []
            while i < len(lines) and not re.match(r"^-{3,}\|\|\|$", lines[i]):
                src_lines.append(lines[i])
                i += 1
            # skip expected s-expr until next header
            title = header_lines[0].strip() if header_lines else f"case_{idx}"
            expect_err = any(":error" in h for h in header_lines)
            src_text = "\n".join(src_lines).strip()
            mod_name = extract_module_name(src_text, f"SyntaxTest_{idx}")
            cases.append(
                TestCase(
                    suite="tlaplus-standard",
                    case_id=f"{rel}#{idx}:{title}",
                    mode="parse_syntax",
                    tla_text=src_text + "\n",
                    cfg_text=None,
                    module_name=mod_name,
                    expect_error=expect_err,
                    metadata={
                        "section": "tlaplus_syntax",
                        "unicode": "unicode" in rel.split(os.sep),
                        "expect_error": expect_err,
                    },
                )
            )
            idx += 1
        i += 1
    return cases


def discover_tlaplus_standard(corpus_dir: str) -> list[TestCase]:
    root = os.path.join(corpus_dir, "tlaplus-standard", "tests")
    if not os.path.isdir(root):
        return []
    cases: list[TestCase] = []

    syn_dir = os.path.join(root, "tlaplus_syntax")
    if os.path.isdir(syn_dir):
        for txt_path in sorted(glob.glob(os.path.join(syn_dir, "**", "*.txt"), recursive=True)):
            rel = os.path.relpath(txt_path, root)
            cases.extend(parse_treesitter_corpus_file(txt_path, rel))

    sem_dir = os.path.join(root, "tlaplus_semantics")
    if os.path.isdir(sem_dir):
        for tla_path in sorted(glob.glob(os.path.join(sem_dir, "*.tla"))):
            rel = os.path.relpath(tla_path, root)
            cases.append(
                TestCase(
                    suite="tlaplus-standard",
                    case_id=rel,
                    mode="parse_semantics",
                    tla_path=tla_path,
                    metadata={"section": "tlaplus_semantics"},
                )
            )

    sem_err_dir = os.path.join(root, "tlaplus_semantic_errors")
    if os.path.isdir(sem_err_dir):
        for tla_path in sorted(glob.glob(os.path.join(sem_err_dir, "*.tla"))):
            rel = os.path.relpath(tla_path, root)
            cases.append(
                TestCase(
                    suite="tlaplus-standard",
                    case_id=rel,
                    mode="parse_semantic_error",
                    tla_path=tla_path,
                    cfg_text="",
                    expect_error=True,
                    metadata={"section": "tlaplus_semantic_errors"},
                )
            )
    return cases


def discover_tla_cfg_dir(base_dir: str, suite_name: str) -> list[TestCase]:
    if not os.path.isdir(base_dir):
        return []
    cases: list[TestCase] = []
    for cfg_path in sorted(glob.glob(os.path.join(base_dir, "**", "*.cfg"), recursive=True)):
        tla_path = os.path.splitext(cfg_path)[0] + ".tla"
        if not os.path.isfile(tla_path):
            continue
        rel = os.path.relpath(cfg_path, base_dir)
        cases.append(
            TestCase(
                suite=suite_name,
                case_id=rel,
                mode="diff",
                tla_path=tla_path,
                cfg_path=cfg_path,
            )
        )
    return cases


def auto_detect_tiger() -> str:
    candidates = [
        os.path.abspath("./zig-out/bin/ttla"),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin", "ttla")),
        os.path.abspath("./zig-out/bin/tiger-tla"),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin", "tiger-tla")),
    ]
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    found = shutil.which("ttla") or shutil.which("tiger-tla")
    if found:
        return found
    return candidates[0]


def auto_detect_tlc_cp() -> str | None:
    env_cp = os.environ.get("TLC_CP")
    if env_cp:
        return env_cp
    jars = [
        "/home/user/tools/tla2tools.jar",
        "/home/user/tools/CommunityModules-deps.jar",
    ]
    present = [j for j in jars if os.path.isfile(j)]
    return os.pathsep.join(present) if present else None


def summarize_results(results: list[CaseResult]) -> dict[str, Any]:
    buckets = ("EXACT_MATCH", "PANIC", "VERDICT_MISMATCH", "COUNT_MISMATCH", "ERRORS")
    total_counts = {b: 0 for b in buckets}
    by_suite: dict[str, dict[str, Any]] = {}

    for r in results:
        total_counts[r.bucket] = total_counts.get(r.bucket, 0) + 1
        st = by_suite.setdefault(
            r.suite,
            {
                "total": 0,
                "buckets": {b: 0 for b in buckets},
                "sub_buckets": collections.Counter(),
                "sections": collections.defaultdict(lambda: {b: 0 for b in buckets}),
            },
        )
        st["total"] += 1
        st["buckets"][r.bucket] += 1
        st["sub_buckets"][r.sub_bucket] += 1
        sec = r.metadata.get("section")
        if sec:
            st["sections"][sec][r.bucket] += 1

    # Convert counters/defaultdicts for JSON serialization
    clean_suites: dict[str, Any] = {}
    for sname, st in by_suite.items():
        clean_suites[sname] = {
            "total": st["total"],
            "buckets": st["buckets"],
            "sub_buckets": dict(st["sub_buckets"].most_common()),
            "sections": {k: dict(v) for k, v in sorted(st["sections"].items())},
        }

    return {
        "total": len(results),
        "buckets": total_counts,
        "suites": clean_suites,
    }


def print_scoreboard(summary: dict[str, Any], elapsed_s: float) -> None:
    print(f"\n=== Corpus Harness Scoreboard ({summary['total']} cases in {elapsed_s:.1f}s) ===")
    header = f"{'SUITE':<26} {'TOTAL':>6} {'EXACT':>7} {'PANIC':>6} {'VERDICT':>8} {'COUNT':>7} {'ERRORS':>7}"
    print(header)
    print("-" * len(header))
    for sname, st in summary["suites"].items():
        b = st["buckets"]
        print(
            f"{sname:<26} {st['total']:>6} {b['EXACT_MATCH']:>7} {b['PANIC']:>6} "
            f"{b['VERDICT_MISMATCH']:>8} {b['COUNT_MISMATCH']:>7} {b['ERRORS']:>7}"
        )
        for sec, sb in st.get("sections", {}).items():
            sec_tot = sum(sb.values())
            print(
                f"  ├─ {sec:<21} {sec_tot:>6} {sb['EXACT_MATCH']:>7} {sb['PANIC']:>6} "
                f"{sb['VERDICT_MISMATCH']:>8} {sb['COUNT_MISMATCH']:>7} {sb['ERRORS']:>7}"
            )
    tb = summary["buckets"]
    print("-" * len(header))
    print(
        f"{'TOTAL':<26} {summary['total']:>6} {tb['EXACT_MATCH']:>7} {tb['PANIC']:>6} "
        f"{tb['VERDICT_MISMATCH']:>8} {tb['COUNT_MISMATCH']:>7} {tb['ERRORS']:>7}"
    )


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="tiger-tla differential & conformance corpus harness")
    p.add_argument("--tiger", default=auto_detect_tiger(), help="Path to tiger-tla binary")
    p.add_argument("--tlc-cp", default=auto_detect_tlc_cp(), help="Java classpath for TLC + CommunityModules")
    p.add_argument("--no-tlc", action="store_true", help="Skip Java TLC comparison (run tiger-tla only)")
    p.add_argument(
        "--corpus-dir",
        default="/home/user/corpus" if os.path.isdir("/home/user/corpus") else ".",
        help="Root directory containing TLA+ corpora",
    )
    p.add_argument(
        "--suite",
        default="all",
        help="Suite name or comma-separated list: " + "|".join(("all",) + ALL_SUITES),
    )
    p.add_argument("--workers", type=int, default=1, help="Model-checker worker threads (-workers N)")
    p.add_argument(
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Parallel test-case execution jobs",
    )
    p.add_argument("--timeout", type=float, default=30.0, help="Per-case timeout in seconds")
    p.add_argument("--tlc-timeout", type=float, default=None, help="Java TLC timeout (default: --timeout)")
    p.add_argument("--json", dest="json_out", default=None, help="Write JSON audit report to path")
    p.add_argument("--vts-dir", default=None, help="Pre-generated ValidationTestSuite output directory")
    p.add_argument("--vts-limit", type=int, default=0, help="Max ValidationTestSuite cases (0 = full stratified)")
    p.add_argument("--vts-all", action="store_true", help="Run ALL generated ValidationTestSuite models")
    p.add_argument("--verbose", action="store_true", help="Print non-EXACT_MATCH cases as they finish")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    args.tiger = os.path.abspath(args.tiger)
    if not os.path.isfile(args.tiger):
        sys.stderr.write(f"error: tiger-tla binary not found at {args.tiger}\n")
        return 2
    if args.workers < 1 or args.jobs < 1 or args.timeout <= 0:
        sys.stderr.write("error: --workers, --jobs, and --timeout must be positive\n")
        return 2

    requested = [s.strip() for s in args.suite.split(",") if s.strip()]
    suites: list[str] = []
    for s in requested:
        if s == "all":
            for a in ALL_SUITES:
                if a not in suites:
                    suites.append(a)
        elif s in ALL_SUITES:
            if s not in suites:
                suites.append(s)
        else:
            sys.stderr.write(f"error: unknown suite {s!r}; expected one of all,{','.join(ALL_SUITES)}\n")
            return 2

    tlc_cp = (
        None
        if args.no_tlc or not args.tlc_cp
        else os.pathsep.join(os.path.abspath(p) for p in args.tlc_cp.split(os.pathsep) if p)
    )
    tlc_timeout = args.tlc_timeout if args.tlc_timeout is not None else args.timeout
    temp_dirs: list[tempfile.TemporaryDirectory[str]] = []

    try:
        all_cases: list[TestCase] = []
        for s in suites:
            if s == "pairs180":
                found = discover_pairs180(args.corpus_dir)
            elif s == "model-checker-hardening":
                found = discover_model_checker_hardening(args.corpus_dir)
            elif s == "validation-test-suite":
                found = discover_vts(args.corpus_dir, args.vts_dir, args.vts_limit, args.vts_all, temp_dirs)
            elif s == "tlaplus-standard":
                found = discover_tlaplus_standard(args.corpus_dir)
            elif s == "apalache":
                found = discover_tla_cfg_dir(os.path.join(args.corpus_dir, "apalache"), "apalache")
            elif s == "ccf":
                ccf_dir = os.path.join(args.corpus_dir, "ccf")
                if not os.path.isdir(ccf_dir):
                    ccf_dir = os.path.join(args.corpus_dir, "CCF")
                found = discover_tla_cfg_dir(ccf_dir, "ccf")
            elif s == "watchlist":
                found = discover_watchlist(args.corpus_dir)
            else:
                found = []
            print(f"[discover] {s}: {len(found)} cases")
            all_cases.extend(found)

        t_start = time.monotonic()
        results: list[CaseResult] = []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = {
                pool.submit(
                    execute_case,
                    tc,
                    args.tiger,
                    tlc_cp,
                    args.workers,
                    args.timeout,
                    tlc_timeout,
                ): tc
                for tc in all_cases
            }
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                if args.verbose and res.bucket != "EXACT_MATCH":
                    print(f"  [{res.bucket}:{res.sub_bucket}] {res.suite}/{res.case_id}: {res.detail}")

        results.sort(key=lambda r: (r.suite, r.case_id))
        elapsed_s = time.monotonic() - t_start
        summary = summarize_results(results)
        print_scoreboard(summary, elapsed_s)

        if args.json_out:
            payload = {
                "meta": {
                    "tiger": args.tiger,
                    "tlc_cp": tlc_cp,
                    "corpus_dir": args.corpus_dir,
                    "suites": suites,
                    "workers": args.workers,
                    "jobs": args.jobs,
                    "timeout_s": args.timeout,
                    "elapsed_s": round(elapsed_s, 2),
                },
                "summary": summary,
                "cases": [dataclasses.asdict(r) for r in results],
            }
            out_dir = os.path.dirname(os.path.abspath(args.json_out))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            print(f"\nWrote JSON audit report to {args.json_out}")

        return 1 if summary["buckets"]["PANIC"] > 0 else 0
    finally:
        for td in temp_dirs:
            td.cleanup()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
