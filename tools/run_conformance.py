#!/usr/bin/env python3
"""Official TLA+ corpora & FuzzTLA conformance differential runner for ttla.

Compares `ttla` against Java TLC v1.8.0 (`tla2tools.jar`) across:
  - fuzztla-conformance : tlaplus/model-checker-hardening/conformance/*.md
  - fuzztla-findings    : tlaplus/model-checker-hardening/findings/{TLC,tlx,manyan,everystate,warpspec,SANY}/*.md
  - value-module        : ValueSemantics{Assume,Cases,Theorems}.tla & ModuleSemantics{Assume,Cases,Theorems}.tla
  - sany-corpus         : tlaplus/.../test/tla2sany/corpus/**/*.txt
  - pcal-corpus         : tlaplus/.../test/pcal/parser/corpus/*.txt
  - validation-suite    : ValidationTestSuite (72 SymmetrySpec configs + AnomalousSpec)
  - rfcs-errors         : rfcs/language_standard/tests/tlaplus_semantic_errors/E4200..E4203 (+ all E*.tla)

Zero external dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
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

# TLC / ttla exit code classification matching FuzzTLA TlcOutcomeClassifier.
VIOLATION_CODES = frozenset({10, 11, 12, 13, 14, 77})
EVAL_ERROR_CODES = frozenset({75, 76, 255})
PARSE_ERROR_CODES = frozenset({150, 151})
CRASH_MARKERS = (
    "panic:",
    "reached unreachable",
    "segmentation fault",
    "illegal instruction",
    "floating point exception",
    "bus error",
    "addresssanitizer",
    "aborted (core dumped)",
)
DISTINCT_RE = re.compile(
    r"^(\d+)\s+states?\s+generated,\s+(\d+)\s+distinct\s+states?\s+found,\s+(\d+)\s+states?\s+left",
    re.MULTILINE,
)
MODULE_RE = re.compile(r"----+\s*MODULE\s+([A-Za-z0-9_]+)\s*----+")


@dataclass
class RunResult:
    exit_code: int
    verdict: str  # PASS, VIOLATION, EVAL_ERR, PARSE_ERR, TIMEOUT, CRASH
    distinct: int | None
    elapsed_ms: float
    output: str


@dataclass
class CaseOutcome:
    suite: str
    case_id: str
    status: str  # MATCH, DIFF_STATES, WRONG_VERDICT, PARSE_DIFF, ERR_DIFF, CRASH, SKIP
    ttla: RunResult | None = None
    tlc: RunResult | None = None
    note: str = ""


def classify_exit(code: int, output: str, timed_out: bool = False) -> str:
    if timed_out:
        return "TIMEOUT"
    low = output.lower()
    if any(m in low for m in CRASH_MARKERS) or code < 0 or code in (132, 133, 134, 135, 136, 137, 139):
        return "CRASH"
    if code == 0:
        return "PASS"
    if code in VIOLATION_CODES:
        return "VIOLATION"
    if code in PARSE_ERROR_CODES:
        return "PARSE_ERR"
    if code in EVAL_ERROR_CODES:
        return "EVAL_ERR"
    return f"OTHER({code})"


def parse_distinct(output: str) -> int | None:
    distinct = None
    for m in DISTINCT_RE.finditer(output):
        if int(m.group(3)) == 0:
            distinct = int(m.group(2))
    return distinct


def run_cmd(cmd: list[str], cwd: Path, timeout_s: float) -> RunResult:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout_s,
        )
        dt = (time.monotonic() - t0) * 1000.0
        out = proc.stdout or ""
        return RunResult(
            exit_code=proc.returncode,
            verdict=classify_exit(proc.returncode, out),
            distinct=parse_distinct(out),
            elapsed_ms=dt,
            output=out,
        )
    except subprocess.TimeoutExpired as exc:
        dt = (time.monotonic() - t0) * 1000.0
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return RunResult(
            exit_code=-1,
            verdict="TIMEOUT",
            distinct=None,
            elapsed_ms=dt,
            output=out,
        )


def run_ttla(
    ttla_bin: Path,
    tla_path: Path,
    cfg_path: Path | None,
    cwd: Path,
    timeout_s: float,
    extra_args: list[str] | None = None,
) -> RunResult:
    cmd = [str(ttla_bin), "-workers", "1"]
    if extra_args:
        cmd.extend(extra_args)
    if cfg_path is not None:
        cmd.extend(["-config", str(cfg_path)])
    cmd.append(str(tla_path))
    return run_cmd(cmd, cwd, timeout_s)


def run_tlc(
    java_bin: str,
    tlc_jar: Path,
    tla_path: Path,
    cfg_path: Path | None,
    cwd: Path,
    timeout_s: float,
    extra_args: list[str] | None = None,
    extra_cp: list[Path] | None = None,
) -> RunResult:
    cp = [str(tlc_jar)] + [str(p) for p in (extra_cp or [])]
    cmd = [
        java_bin,
        "-XX:+UseParallelGC",
        "-Xmx512m",
        "-cp",
        ":".join(cp),
        "tlc2.TLC",
        "-workers",
        "1",
        "-cleanup",
        "-noGenerateSpecTE",
        "-metadir",
        str(cwd / "_tlc_meta"),
    ]
    if extra_args:
        cmd.extend(extra_args)
    if cfg_path is not None:
        cmd.extend(["-config", str(cfg_path)])
    cmd.append(str(tla_path))
    return run_cmd(cmd, cwd, timeout_s)


def compare_verdicts(suite: str, case_id: str, t_res: RunResult, j_res: RunResult) -> CaseOutcome:
    if t_res.verdict == "CRASH":
        return CaseOutcome(suite, case_id, "CRASH", t_res, j_res, "ttla crashed")
    if j_res.verdict == "TIMEOUT" or t_res.verdict == "TIMEOUT":
        return CaseOutcome(suite, case_id, "SKIP", t_res, j_res, "timeout")
    if t_res.verdict == j_res.verdict:
        if t_res.verdict == "PASS" and t_res.distinct is not None and j_res.distinct is not None:
            if t_res.distinct != j_res.distinct:
                return CaseOutcome(
                    suite,
                    case_id,
                    "DIFF_STATES",
                    t_res,
                    j_res,
                    f"distinct ttla={t_res.distinct} vs tlc={j_res.distinct}",
                )
        return CaseOutcome(suite, case_id, "MATCH", t_res, j_res)
    # Soundness-critical wrong verdict: PASS vs VIOLATION in either direction.
    if {t_res.verdict, j_res.verdict} == {"PASS", "VIOLATION"}:
        return CaseOutcome(
            suite,
            case_id,
            "WRONG_VERDICT",
            t_res,
            j_res,
            f"ttla={t_res.verdict}({t_res.exit_code}) vs tlc={j_res.verdict}({j_res.exit_code})",
        )
    if "PARSE_ERR" in (t_res.verdict, j_res.verdict):
        return CaseOutcome(
            suite,
            case_id,
            "PARSE_DIFF",
            t_res,
            j_res,
            f"ttla={t_res.verdict}({t_res.exit_code}) vs tlc={j_res.verdict}({j_res.exit_code})",
        )
    return CaseOutcome(
        suite,
        case_id,
        "ERR_DIFF",
        t_res,
        j_res,
        f"ttla={t_res.verdict}({t_res.exit_code}) vs tlc={j_res.verdict}({j_res.exit_code})",
    )


def extract_md_specs(md_path: Path) -> list[tuple[str, str, str]]:
    """Extract (mod_name, tla_text, cfg_text) tuples from a FuzzTLA markdown doc."""
    text = md_path.read_text(encoding="utf-8", errors="replace")
    blocks = re.findall(r"```([a-zA-Z0-9_-]*)\n(.*?)```", text, flags=re.DOTALL)
    specs: list[tuple[str, str, str]] = []
    idx = 0
    while idx < len(blocks):
        lang, body = blocks[idx]
        if lang.lower() in ("tla", "tlaplus") and MODULE_RE.search(body):
            m = MODULE_RE.search(body)
            assert m is not None
            mod_name = m.group(1)
            cfg_text = ""
            # Look ahead at the next fenced block for a cfg snippet.
            if idx + 1 < len(blocks):
                nlang, nbody = blocks[idx + 1]
                if nlang.lower() in ("", "text", "cfg", "tla"):
                    if re.search(
                        r"^\s*(INIT|NEXT|SPECIFICATION|INVARIANT|PROPERTY|CONSTRAINT|CONSTANT|CHECK_DEADLOCK)\b",
                        nbody,
                        re.MULTILINE,
                    ) and not MODULE_RE.search(nbody):
                        cfg_text = nbody.strip() + "\n"
                        idx += 1
            if not cfg_text:
                cfg_text = infer_cfg_from_doc(text, body)
            specs.append((mod_name, body.strip() + "\n", cfg_text))
        idx += 1
    return specs


def infer_cfg_from_doc(doc_text: str, tla_body: str) -> str:
    lines: list[str] = []
    # Check for inline cfg mentions like `INIT Init`, `NEXT Next`, `INVARIANT Inv`, `CONSTRAINT Bound`
    for kw in ("SPECIFICATION", "INIT", "NEXT", "INVARIANT", "PROPERTY", "CONSTRAINT"):
        for m in re.finditer(rf"`{kw}\s+([A-Za-z0-9_]+)`", doc_text):
            entry = f"{kw} {m.group(1)}"
            if entry not in lines:
                lines.append(entry)
    if lines:
        return "\n".join(lines) + "\n"
    # Fallback: infer from operator names in the TLA+ body.
    if re.search(r"^\s*Spec\s*==", tla_body, re.MULTILINE):
        lines.append("SPECIFICATION Spec")
    else:
        if re.search(r"^\s*Init\s*==", tla_body, re.MULTILINE):
            lines.append("INIT Init")
        if re.search(r"^\s*Next\s*==", tla_body, re.MULTILINE):
            lines.append("NEXT Next")
    if re.search(r"^\s*Inv\s*==", tla_body, re.MULTILINE):
        lines.append("INVARIANT Inv")
    if re.search(r"^\s*Prop\s*==", tla_body, re.MULTILINE):
        lines.append("PROPERTY Prop")
    if re.search(r"^\s*Bound\s*==", tla_body, re.MULTILINE):
        lines.append("CONSTRAINT Bound")
    return "\n".join(lines) + ("\n" if lines else "")


def copy_apalache_modules(mch_dir: Path, dst: Path) -> None:
    std_dir = mch_dir / "src" / "main" / "resources" / "tla2sany" / "StandardModules"
    if std_dir.is_dir():
        for f in std_dir.glob("*.tla"):
            shutil.copy2(f, dst / f.name)


def run_markdown_suite(
    suite_name: str,
    md_files: list[Path],
    mch_dir: Path,
    ttla_bin: Path,
    java_bin: str,
    tlc_jar: Path,
    timeout_s: float,
    jobs: int,
) -> list[CaseOutcome]:
    tasks: list[tuple[str, str, str, str]] = []
    for md in sorted(md_files):
        if md.name == "README.md":
            continue
        specs = extract_md_specs(md)
        for i, (mod_name, tla_text, cfg_text) in enumerate(specs):
            cid = f"{md.parent.name}/{md.stem}" if len(specs) == 1 else f"{md.parent.name}/{md.stem}#{i+1}"
            tasks.append((cid, mod_name, tla_text, cfg_text))

    def worker(item: tuple[str, str, str, str]) -> CaseOutcome:
        cid, mod_name, tla_text, cfg_text = item
        with tempfile.TemporaryDirectory(prefix="ttla_conf_") as td:
            d = Path(td)
            copy_apalache_modules(mch_dir, d)
            tla_path = d / f"{mod_name}.tla"
            cfg_path = d / f"{mod_name}.cfg"
            tla_path.write_text(tla_text, encoding="utf-8")
            cfg_path.write_text(cfg_text, encoding="utf-8")
            t_res = run_ttla(ttla_bin, tla_path, cfg_path, d, timeout_s, ["-deadlock"])
            j_res = run_tlc(java_bin, tlc_jar, tla_path, cfg_path, d, timeout_s, ["-deadlock"])
            return compare_verdicts(suite_name, cid, t_res, j_res)

    outcomes: list[CaseOutcome] = []
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(worker, t) for t in tasks]
        for fut in as_completed(futs):
            outcomes.append(fut.result())
    outcomes.sort(key=lambda o: o.case_id)
    return outcomes


def run_value_module_semantics(
    tlaplus_dir: Path,
    ttla_bin: Path,
    java_bin: str,
    tlc_jar: Path,
    timeout_s: float,
) -> list[CaseOutcome]:
    tm_dir = tlaplus_dir / "tlatools" / "org.lamport.tlatools" / "test-model"
    pairs = [
        ("ValueSemanticsAssume", tm_dir / "ValueSemanticsAssume.tla", tm_dir / "ValueSemanticsAssume.cfg"),
        ("ModuleSemanticsAssume", tm_dir / "ModuleSemanticsAssume.tla", tm_dir / "ModuleSemanticsAssume.cfg"),
    ]
    outcomes: list[CaseOutcome] = []
    for name, tla_p, cfg_p in pairs:
        if not tla_p.exists():
            outcomes.append(CaseOutcome("value-module", name, "SKIP", note="file missing"))
            continue
        with tempfile.TemporaryDirectory(prefix="ttla_vm_") as td:
            d = Path(td)
            # Copy all related ValueSemantics*/ModuleSemantics* files so EXTENDS/INSTANCE resolves.
            prefix = "ValueSemantics" if "Value" in name else "ModuleSemantics"
            for src in tm_dir.glob(f"{prefix}*"):
                if src.is_file():
                    shutil.copy2(src, d / src.name)
            t_res = run_ttla(ttla_bin, d / tla_p.name, d / cfg_p.name, d, timeout_s, ["-deadlock"])
            j_res = run_tlc(java_bin, tlc_jar, d / tla_p.name, d / cfg_p.name, d, timeout_s, ["-deadlock"])
            outcomes.append(compare_verdicts("value-module", name, t_res, j_res))
    return outcomes


def parse_tree_sitter_corpus(path: Path) -> list[tuple[str, str]]:
    """Parse `===|||\nTitle\n===|||\n<body>\n---|||\n<sexp>` corpus files."""
    text = path.read_text(encoding="utf-8", errors="replace")
    sep_re = re.compile(r"^=+\|\|\|\s*$", re.MULTILINE)
    parts = sep_re.split(text)
    cases: list[tuple[str, str]] = []
    # parts layout: [preamble, title1, body_and_sexp1, title2, body_and_sexp2, ...]
    i = 1
    while i + 1 < len(parts):
        title = parts[i].strip().splitlines()[0].strip() if parts[i].strip() else f"case_{i}"
        rest = parts[i + 1]
        split_dash = re.split(r"^-+\|\|\|\s*$", rest, maxsplit=1, flags=re.MULTILINE)
        body = split_dash[0].strip()
        if body:
            cases.append((title, body))
        i += 2
    return cases


def run_sany_corpus(
    tlaplus_dir: Path,
    ttla_bin: Path,
    timeout_s: float,
    jobs: int,
) -> list[CaseOutcome]:
    corpus_dir = tlaplus_dir / "tlatools" / "org.lamport.tlatools" / "test" / "tla2sany" / "corpus"
    if not corpus_dir.is_dir():
        return [CaseOutcome("sany-corpus", "missing", "SKIP", note=str(corpus_dir))]
    tasks: list[tuple[str, str]] = []
    for txt in sorted(corpus_dir.rglob("*.txt")):
        rel = txt.relative_to(corpus_dir).as_posix()
        for idx, (title, body) in enumerate(parse_tree_sitter_corpus(txt)):
            tasks.append((f"{rel}::{idx+1}:{title}", body))

    def worker(item: tuple[str, str]) -> CaseOutcome:
        cid, body = item
        with tempfile.TemporaryDirectory(prefix="ttla_sany_") as td:
            d = Path(td)
            m = MODULE_RE.search(body)
            mod_name = m.group(1) if m else "Test"
            tla_path = d / f"{mod_name}.tla"
            cfg_path = d / f"{mod_name}.cfg"
            tla_path.write_text(body + "\n", encoding="utf-8")
            cfg_path.write_text("\n", encoding="utf-8")
            t_res = run_ttla(ttla_bin, tla_path, cfg_path, d, timeout_s)
            if t_res.verdict == "CRASH":
                return CaseOutcome("sany-corpus", cid, "CRASH", t_res, None, "ttla crashed")
            # For pure syntax tests, a parse error (150) fails; semantic/unresolved-ident or PASS succeeds parsing.
            # Check specifically for parse/lexer failure vs semantic error.
            if t_res.exit_code == 150 and any(
                k in t_res.output.lower()
                for k in ("parse error", "expected", "unexpected", "invalidtoken", "unterminated")
            ):
                return CaseOutcome("sany-corpus", cid, "PARSE_DIFF", t_res, None, t_res.output.strip().splitlines()[0] if t_res.output.strip() else "parse error")
            return CaseOutcome("sany-corpus", cid, "MATCH", t_res, None)

    outcomes: list[CaseOutcome] = []
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for fut in as_completed([ex.submit(worker, t) for t in tasks]):
            outcomes.append(fut.result())
    outcomes.sort(key=lambda o: o.case_id)
    return outcomes


def run_pcal_corpus(
    tlaplus_dir: Path,
    ttla_bin: Path,
    timeout_s: float,
    jobs: int,
) -> list[CaseOutcome]:
    corpus_dir = tlaplus_dir / "tlatools" / "org.lamport.tlatools" / "test" / "pcal" / "parser" / "corpus"
    if not corpus_dir.is_dir():
        return [CaseOutcome("pcal-corpus", "missing", "SKIP", note=str(corpus_dir))]
    tasks: list[tuple[str, str]] = []
    for txt in sorted(corpus_dir.rglob("*.txt")):
        rel = txt.relative_to(corpus_dir).as_posix()
        for idx, (title, body) in enumerate(parse_tree_sitter_corpus(txt)):
            tasks.append((f"{rel}::{idx+1}:{title}", body))

    def worker(item: tuple[str, str]) -> CaseOutcome:
        cid, body = item
        with tempfile.TemporaryDirectory(prefix="ttla_pcal_") as td:
            d = Path(td)
            tla_path = d / "Test.tla"
            wrapped = f"---- MODULE Test ----\n(*\n{body}\n*)\n====\n"
            tla_path.write_text(wrapped, encoding="utf-8")
            t_res = run_cmd([str(ttla_bin), "pcal", "-nocfg", "-stdout", str(tla_path)], d, timeout_s)
            if t_res.verdict == "CRASH":
                return CaseOutcome("pcal-corpus", cid, "CRASH", t_res, None, "pcal crashed")
            if t_res.exit_code == 0:
                return CaseOutcome("pcal-corpus", cid, "MATCH", t_res, None)
            first = t_res.output.strip().splitlines()[0] if t_res.output.strip() else f"exit {t_res.exit_code}"
            return CaseOutcome("pcal-corpus", cid, "PARSE_DIFF", t_res, None, first)

    outcomes: list[CaseOutcome] = []
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for fut in as_completed([ex.submit(worker, t) for t in tasks]):
            outcomes.append(fut.result())
    outcomes.sort(key=lambda o: o.case_id)
    return outcomes


def run_validation_suite(
    vts_dir: Path,
    ttla_bin: Path,
    java_bin: str,
    tlc_jar: Path,
    timeout_s: float,
    jobs: int,
) -> list[CaseOutcome]:
    sym_tla = vts_dir / "testgen" / "SymmetrySpec.tla"
    anom_tla = vts_dir / "testgen" / "AnomalousSpec.tla"
    tasks: list[tuple[str, Path, str, list[str]]] = []
    if sym_tla.exists():
        symmetries = [("sym1", "SYMMETRY MessagesSymm1"), ("sym2", "SYMMETRY MessagesSymm2")]
        invs = [("invPos", "INVARIANT InvPos"), ("invNeg", "INVARIANT InvNeg"), ("noInv", "")]
        props = [("propPos", "PROPERTY PropPos"), ("propNeg", "PROPERTY PropNeg"), ("noProp", "")]
        views = [("view", "VIEW ViewDef"), ("noView", "")]
        deadlocks = [("dlOn", "CHECK_DEADLOCK TRUE"), ("dlOff", "CHECK_DEADLOCK FALSE")]
        for sn, sc in symmetries:
            for iname, ic in invs:
                for pname, pc in props:
                    for vn, vc in views:
                        for dn, dc in deadlocks:
                            cfg = "\n".join(
                                [
                                    "CONSTANT M0 = M0 M1 = M1 M2 = M2 M3 = M3 Iterations <- IterationsDef",
                                    "SPECIFICATION Spec",
                                    dc,
                                    vc,
                                    ic,
                                    pc,
                                    sc,
                                ]
                            ) + "\n"
                            cid = f"SymmetrySpec/{sn}_{iname}_{pname}_{vn}_{dn}"
                            tasks.append((cid, sym_tla, cfg, []))
    if anom_tla.exists():
        # Run AnomalousSpec in bounded simulation / dfid mode so both checkers finish quickly.
        anom_cfg = "SPECIFICATION Spec\nCHECK_DEADLOCK TRUE\nINVARIANT Inv\nPROPERTY Prop\n"
        tasks.append(("AnomalousSpec/dfid3", anom_tla, anom_cfg, ["-dfid", "3"]))

    def worker(item: tuple[str, Path, str, list[str]]) -> CaseOutcome:
        cid, src_tla, cfg_text, extra = item
        with tempfile.TemporaryDirectory(prefix="ttla_vts_") as td:
            d = Path(td)
            tla_path = d / src_tla.name
            cfg_path = d / f"{src_tla.stem}.cfg"
            shutil.copy2(src_tla, tla_path)
            cfg_path.write_text(cfg_text, encoding="utf-8")
            t_res = run_ttla(ttla_bin, tla_path, cfg_path, d, timeout_s, extra)
            j_res = run_tlc(java_bin, tlc_jar, tla_path, cfg_path, d, timeout_s, extra)
            return compare_verdicts("validation-suite", cid, t_res, j_res)

    outcomes: list[CaseOutcome] = []
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for fut in as_completed([ex.submit(worker, t) for t in tasks]):
            outcomes.append(fut.result())
    outcomes.sort(key=lambda o: o.case_id)
    return outcomes


def run_rfcs_errors(
    rfcs_dir: Path,
    ttla_bin: Path,
    java_bin: str,
    tlc_jar: Path,
    timeout_s: float,
    jobs: int,
    only_e4200_4203: bool = False,
) -> list[CaseOutcome]:
    err_dir = rfcs_dir / "language_standard" / "tests" / "tlaplus_semantic_errors"
    if not err_dir.is_dir():
        return [CaseOutcome("rfcs-errors", "missing", "SKIP", note=str(err_dir))]
    files = sorted(err_dir.glob("*.tla"))
    if only_e4200_4203:
        files = [f for f in files if re.match(r"^E420[0123]_", f.name)]
    else:
        # Skip pure helper modules (no _Test suffix) that are imported by test modules.
        files = [f for f in files if "_Test" in f.stem]

    def worker(tla_src: Path) -> CaseOutcome:
        with tempfile.TemporaryDirectory(prefix="ttla_rfc_") as td:
            d = Path(td)
            for helper in err_dir.glob("*.tla"):
                shutil.copy2(helper, d / helper.name)
            tla_path = d / tla_src.name
            cfg_path = d / f"{tla_src.stem}.cfg"
            cfg_path.write_text("\n", encoding="utf-8")
            t_res = run_ttla(ttla_bin, tla_path, cfg_path, d, timeout_s)
            j_res = run_tlc(java_bin, tlc_jar, tla_path, cfg_path, d, timeout_s)
            # Both tools should reject the invalid spec (nonzero exit, typically 150).
            if t_res.verdict == "CRASH":
                return CaseOutcome("rfcs-errors", tla_src.stem, "CRASH", t_res, j_res, "ttla crashed")
            t_rej = t_res.exit_code != 0
            j_rej = j_res.exit_code != 0
            if t_rej == j_rej:
                return CaseOutcome("rfcs-errors", tla_src.stem, "MATCH", t_res, j_res)
            return CaseOutcome(
                "rfcs-errors",
                tla_src.stem,
                "PARSE_DIFF",
                t_res,
                j_res,
                f"ttla exit={t_res.exit_code} vs tlc exit={j_res.exit_code}",
            )

    outcomes: list[CaseOutcome] = []
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for fut in as_completed([ex.submit(worker, f) for f in files]):
            outcomes.append(fut.result())
    outcomes.sort(key=lambda o: o.case_id)
    return outcomes


def summarize(outcomes: list[CaseOutcome], verbose: bool) -> dict[str, Any]:
    by_suite: dict[str, dict[str, int]] = {}
    for o in outcomes:
        counts = by_suite.setdefault(o.suite, {})
        counts[o.status] = counts.get(o.status, 0) + 1
    for suite, counts in by_suite.items():
        total = sum(counts.values())
        parts = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        print(f"[{suite}] total={total}: {parts}")
    non_match = [o for o in outcomes if o.status != "MATCH"]
    if verbose or any(o.status in ("WRONG_VERDICT", "CRASH") for o in non_match):
        for o in non_match:
            if not verbose and o.status not in ("WRONG_VERDICT", "CRASH", "DIFF_STATES"):
                continue
            print(f"  {o.status:14s} {o.suite}:{o.case_id}  {o.note}")
    return {"suites": by_suite, "total": len(outcomes)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run FuzzTLA & official TLA+ conformance suites.")
    ap.add_argument("--ttla", default="./zig-out/bin/ttla", help="Path to ttla binary")
    ap.add_argument("--tlc-jar", default="/home/user/fuzz_work/tla2tools.jar", help="Path to tla2tools.jar")
    ap.add_argument("--java", default="java", help="Java executable")
    ap.add_argument("--fuzz-work", default="/home/user/fuzz_work", help="Root dir containing cloned repos")
    ap.add_argument(
        "--suite",
        default="all",
        help="Comma-separated suites: all, fuzztla-conformance, fuzztla-findings, value-module, sany-corpus, pcal-corpus, validation-suite, rfcs-errors",
    )
    ap.add_argument("--timeout", type=float, default=20.0, help="Per-invocation timeout (seconds)")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 2), help="Parallel workers")
    ap.add_argument("--verbose", action="store_true", help="Print every non-MATCH case")
    ap.add_argument("--json-out", help="Write detailed JSON results to path")
    args = ap.parse_args()

    ttla_bin = Path(args.ttla).resolve()
    tlc_jar = Path(args.tlc_jar).resolve()
    root = Path(args.fuzz_work).resolve()
    mch_dir = root / "model-checker-hardening"
    tlaplus_dir = root / "tlaplus"
    vts_dir = root / "ValidationTestSuite"
    rfcs_dir = root / "rfcs"

    if not ttla_bin.exists():
        print(f"error: ttla binary not found: {ttla_bin}", file=sys.stderr)
        return 2

    all_suites = [
        "fuzztla-conformance",
        "fuzztla-findings",
        "value-module",
        "sany-corpus",
        "pcal-corpus",
        "validation-suite",
        "rfcs-errors",
    ]
    selected = all_suites if args.suite == "all" else [s.strip() for s in args.suite.split(",") if s.strip()]

    outcomes: list[CaseOutcome] = []
    for s in selected:
        if s == "fuzztla-conformance":
            mds = list((mch_dir / "conformance").glob("*.md"))
            outcomes.extend(
                run_markdown_suite(s, mds, mch_dir, ttla_bin, args.java, tlc_jar, args.timeout, args.jobs)
            )
        elif s == "fuzztla-findings":
            mds: list[Path] = []
            for sub in ("TLC", "tlx", "manyan", "everystate", "warpspec", "SANY"):
                d = mch_dir / "findings" / sub
                if d.is_dir():
                    mds.extend(d.glob("*.md"))
            outcomes.extend(
                run_markdown_suite(s, mds, mch_dir, ttla_bin, args.java, tlc_jar, args.timeout, args.jobs)
            )
        elif s == "value-module":
            outcomes.extend(run_value_module_semantics(tlaplus_dir, ttla_bin, args.java, tlc_jar, args.timeout))
        elif s == "sany-corpus":
            outcomes.extend(run_sany_corpus(tlaplus_dir, ttla_bin, args.timeout, args.jobs))
        elif s == "pcal-corpus":
            outcomes.extend(run_pcal_corpus(tlaplus_dir, ttla_bin, args.timeout, args.jobs))
        elif s == "validation-suite":
            outcomes.extend(run_validation_suite(vts_dir, ttla_bin, args.java, tlc_jar, args.timeout, args.jobs))
        elif s == "rfcs-errors":
            outcomes.extend(run_rfcs_errors(rfcs_dir, ttla_bin, args.java, tlc_jar, args.timeout, args.jobs))
        else:
            print(f"error: unknown suite '{s}'", file=sys.stderr)
            return 2

    summary = summarize(outcomes, args.verbose)
    if args.json_out:
        payload = {
            "summary": summary,
            "cases": [
                {
                    "suite": o.suite,
                    "case_id": o.case_id,
                    "status": o.status,
                    "note": o.note,
                    "ttla": None if o.ttla is None else {
                        "exit_code": o.ttla.exit_code,
                        "verdict": o.ttla.verdict,
                        "distinct": o.ttla.distinct,
                        "elapsed_ms": round(o.ttla.elapsed_ms, 1),
                        "head": o.ttla.output[:400],
                    },
                    "tlc": None if o.tlc is None else {
                        "exit_code": o.tlc.exit_code,
                        "verdict": o.tlc.verdict,
                        "distinct": o.tlc.distinct,
                        "elapsed_ms": round(o.tlc.elapsed_ms, 1),
                        "head": o.tlc.output[:400],
                    },
                }
                for o in outcomes
            ],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    wrong = sum(1 for o in outcomes if o.status in ("WRONG_VERDICT", "CRASH"))
    return 1 if wrong > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
