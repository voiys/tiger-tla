#!/usr/bin/env python3
"""Unified lint orchestrator: ast-grep, zlinter, zwanzig, jscpd ratchet (stdlib only).

  --mode precommit [--staged | --files f ...]   fast, scoped to changed files
  --mode sweep                                  whole-repo report
  --mode self-test                              prove the tooling itself still works

Fail loud: a missing tool, a timeout, unparsable output or any violation makes the
run exit 1. Nothing is silently skipped except tools with no applicable files.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tokenize
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HYGIENE = REPO_ROOT / "tools" / "hygiene"
LINT_DIR = REPO_ROOT / "tools" / "lint"

AST_GREP_EXTS = {".zig", ".h", ".c", ".py", ".ts", ".tsx", ".mjs", ".js"}
# Rules whose inline suppression is itself a violation in sweep mode.
# In precommit mode ALL suppressedMessages are forbidden.
NON_SUPPRESSIBLE_PREFIXES = ("tiger_",)
NON_SUPPRESSIBLE_RULES = {
    "require_fmt",
    "file_naming",
    "no_comment_out_code",
    "no_literal_only_bool_expression",
    "no_todo",
    "switch_case_ordering",
    "no_unused",
    "field_naming",
    "no_hidden_allocations",
    "no_empty_block",
}

T_SHORT = 120
T_MED = 300
T_LONG = 900

_ZWANZIG_DISABLE_RE = re.compile(r"\bzwanzig-disable(?:-next-line)?\b(.*)")


# --------------------------------------------------------------------------
# result plumbing
# --------------------------------------------------------------------------

@dataclass
class ToolResult:
    name: str
    ok: bool
    ms: int
    output: str


class ToolFailure(Exception):
    """Raised inside a tool runner; message becomes the tool's failure output."""


def run(
    cmd: list[str],
    timeout: int,
    cwd: Path = REPO_ROOT,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout
        )
    except FileNotFoundError:
        raise ToolFailure(f"missing executable: {cmd[0]}")
    except subprocess.TimeoutExpired:
        short = " ".join(cmd[:6]) + (" ..." if len(cmd) > 6 else "")
        raise ToolFailure(f"timed out after {timeout}s: {short}")


def combined(p: subprocess.CompletedProcess) -> str:
    return (p.stdout + ("\n" if p.stdout and p.stderr else "") + p.stderr).strip()


def timed(name: str, fn) -> ToolResult:
    start = time.monotonic()
    try:
        ok, out = fn()
    except ToolFailure as e:
        ok, out = False, str(e)
    except (OSError, ValueError, KeyError, TypeError) as e:  # loud, never swallowed
        ok, out = False, f"{type(e).__name__}: {e}"
    return ToolResult(name, ok, int((time.monotonic() - start) * 1000), out)


def need_tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise ToolFailure(f"{name} not found on PATH (install via mise; see mise.toml)")
    return found


def parse_json_blob(stdout: str, what: str, stderr: str = ""):
    start = min((i for i in (stdout.find("{"), stdout.find("[")) if i >= 0), default=-1)
    detail = f"stdout:\n{stdout[:1500]}" + (f"\nstderr:\n{stderr[:1500]}" if stderr.strip() else "")
    if start < 0:
        raise ToolFailure(f"{what}: no JSON in output:\n{detail}")
    try:
        return json.JSONDecoder().raw_decode(stdout[start:])[0]
    except json.JSONDecodeError as e:
        raise ToolFailure(f"{what}: unparsable JSON ({e}):\n{detail}")


def resolve_cfg(work_root: Path, rel: str) -> Path:
    cand = work_root / rel
    if cand.is_file():
        return cand
    fallback = REPO_ROOT / rel
    if fallback.is_file():
        return fallback
    raise ToolFailure(f"missing config file: {rel}")


# --------------------------------------------------------------------------
# comment extraction & multi-language inline suppression audit
# --------------------------------------------------------------------------

def iter_comments(path: Path, text: str):
    """Yield (1-based line, comment_text) for real comments in Python / Zig / C / JS / TS."""
    suffix = path.suffix
    if suffix == ".py":
        try:
            tokens = tokenize.generate_tokens(io.StringIO(text).readline)
            for tok_type, tok_str, (line, _), _, _ in tokens:
                if tok_type == tokenize.COMMENT:
                    yield line, tok_str
        except tokenize.TokenError:
            # Malformed Python will fail compilation/ast-grep; still scan `#` lines conservatively.
            for idx, ln in enumerate(text.splitlines(), 1):
                pos = ln.find("#")
                if pos >= 0:
                    yield idx, ln[pos:]
        return

    is_zig = suffix == ".zig"
    is_js = suffix in {".ts", ".tsx", ".js", ".mjs"}
    n = len(text)
    i = 0
    line = 1
    while i < n:
        ch = text[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        # Zig multiline string literal `\\...` runs to end of line; never a comment.
        if is_zig and ch == "\\" and i + 1 < n and text[i + 1] == "\\":
            nl = text.find("\n", i)
            if nl < 0:
                break
            i = nl
            continue
        # Line comment `//...`
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i)
            end = n if nl < 0 else nl
            yield line, text[i:end]
            i = end
            continue
        # Block comment `/*...*/` (C / JS / TS; Zig has no block comments)
        if not is_zig and ch == "/" and i + 1 < n and text[i + 1] == "*":
            start_line = line
            end = text.find("*/", i + 2)
            chunk = text[i:] if end < 0 else text[i : end + 2]
            yield start_line, chunk
            line += chunk.count("\n")
            i = n if end < 0 else end + 2
            continue
        # Quoted string / char / template literal
        if ch == '"' or ch == "'" or (is_js and ch == "`"):
            quote = ch
            i += 1
            while i < n:
                c = text[i]
                if c == "\\":
                    if i + 1 < n and text[i + 1] == "\n":
                        line += 1
                    i += 2
                    continue
                if c == "\n":
                    line += 1
                    if quote != "`":
                        i += 1
                        break
                if c == quote:
                    i += 1
                    break
                i += 1
            continue
        i += 1


def load_precommit_zwanzig_rules(work_root: Path) -> set[str]:
    cfg_path = resolve_cfg(work_root, ".zwanzig.precommit.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rules = set(cfg.get("enabled_rules", []))
    if not rules:
        raise ToolFailure(f"{cfg_path} defines no enabled_rules")
    return rules


def check_zwanzig_disable_comment(comment: str, precommit_rules: set[str]) -> str | None:
    """Return a violation reason if `comment` suppresses a precommit zwanzig rule."""
    m = _ZWANZIG_DISABLE_RE.search(comment)
    if not m:
        return None
    rest = m.group(1).strip()
    if not rest.startswith(":"):
        return "bare zwanzig-disable suppresses all precommit rules"
    body = rest[1:].strip()
    if not body:
        return "zwanzig-disable with empty rule list suppresses all rules"
    tokens = [tok.strip() for tok in body.split(",") if tok.strip()]
    if not tokens:
        return "zwanzig-disable with empty rule list suppresses all rules"
    for tok in tokens:
        # zwanzig trims each comma-separated token; also catch trailing notes after whitespace
        rule_id = tok.split()[0] if tok.split() else ""
        if rule_id in precommit_rules:
            return f"zwanzig-disable targets precommit rule `{rule_id}`"
    return None


def tool_suppression_audit(files: list[str], work_root: Path):
    precommit_zwanzig = load_precommit_zwanzig_rules(work_root)
    ast_grep_token = "ast-grep-" + "ignore"
    hits: list[str] = []
    for rel in files:
        p = work_root / rel
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for line, comment in iter_comments(p, text):
            if ast_grep_token in comment:
                hits.append(f"{rel}:{line}: inline {ast_grep_token} suppression is forbidden")
            if p.suffix == ".zig":
                reason = check_zwanzig_disable_comment(comment, precommit_zwanzig)
                if reason:
                    hits.append(f"{rel}:{line}: {reason}")
    return not hits, "\n".join(hits)


# --------------------------------------------------------------------------
# individual tools
# --------------------------------------------------------------------------

def tool_ast_grep_precommit(files: list[str], work_root: Path):
    exe = need_tool("ast-grep")
    cfg = resolve_cfg(work_root, "sgconfig.yml")
    cmd = [exe, "scan", "--config", str(cfg), "--min-severity", "error", "--report-style", "short", *files]
    p = run(cmd, T_SHORT, cwd=work_root)
    return p.returncode == 0, combined(p)


def zlinter_messages(doc: dict, key: str) -> list[dict]:
    out: list[dict] = []
    results = doc.get("results")
    if not isinstance(results, list):
        raise ToolFailure(f"zlinter JSON has no 'results' list: keys={sorted(doc)}")
    for r in results:
        for m in r.get(key, []):
            out.append({**m, "filePath": r.get("filePath", "?")})
    return out


def is_non_suppressible(rule: str) -> bool:
    return rule in NON_SUPPRESSIBLE_RULES or rule.startswith(NON_SUPPRESSIBLE_PREFIXES)


def fmt_msg(m: dict) -> str:
    return (
        f"{m.get('filePath', '?')}:{m.get('line', '?')}:{m.get('column', '?')} "
        f"[{m.get('ruleId', '?')}] {m.get('message', '')}"
    )


def audit_suppressions(doc: dict, all_rules: bool = False) -> list[str]:
    return [
        f"non-suppressible rule suppressed inline: {fmt_msg(m)}"
        for m in zlinter_messages(doc, "suppressedMessages")
        if all_rules or is_non_suppressible(str(m.get("ruleId", "")))
    ]


def tool_zlinter_precommit(files: list[str], work_root: Path):
    run_sh = LINT_DIR / "run.sh"
    if not run_sh.is_file():
        raise ToolFailure(f"missing {run_sh}")
    env = {**os.environ, "ZLINTER_CWD": str(work_root)}
    p = run(["sh", str(run_sh), "precommit", "--format", "json", "--include", *files], T_LONG, cwd=work_root, env=env)
    doc = parse_json_blob(p.stdout, "zlinter", p.stderr)
    lines = [
        f"{'error' if m.get('severity') == 2 else 'warn'} {fmt_msg(m)}"
        for m in zlinter_messages(doc, "messages")
    ]
    problems = audit_suppressions(doc, all_rules=True)
    ok = p.returncode == 0 and not problems
    if p.returncode != 0 and not lines:
        lines.append(f"zlinter exited {p.returncode} without messages:\n{combined(p)}")
    return ok, "\n".join(lines + problems)


def zwanzig_binary() -> str:
    p = run([sys.executable, str(HYGIENE / "ensure_zwanzig.py")], T_MED)
    if p.returncode != 0:
        raise ToolFailure(f"ensure_zwanzig failed:\n{combined(p)}")
    path = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    if not path or not Path(path).is_file():
        raise ToolFailure(f"ensure_zwanzig returned no usable binary path: {p.stdout!r}")
    return path


def tool_zwanzig_precommit(files: list[str], work_root: Path):
    # Passing >1 partial file makes zwanzig's cross-file unused-decl flag pub exports
    # referenced by unstaged files; zlinter no_unused covers single-file dead code and
    # sweep runs full-repo cross-file unused-decl. Never mix --config with --skip (in
    # zwanzig v0.18.0 --skip overrides enabled_rules and re-enables disabled rules).
    cfg_path = resolve_cfg(work_root, ".zwanzig.precommit.json")
    if len(files) > 1:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        rules = [r for r in cfg.get("enabled_rules", []) if r != "unused-decl"]
        if not rules:
            raise ToolFailure(f"{cfg_path} has no multi-file enabled_rules")
        cmd = [zwanzig_binary()]
        for r in rules:
            cmd.extend(["--do", r])
    else:
        cmd = [zwanzig_binary(), "--config", str(cfg_path)]
    cmd.extend(files)
    p = run(cmd, T_SHORT, cwd=work_root)
    return p.returncode == 0, "\n".join(
        ln for ln in combined(p).splitlines() if not ln.startswith("info(")
    )


def tool_jscpd_precommit(files: list[str], work_root: Path):
    cmd = [sys.executable, str(HYGIENE / "jscpd_ratchet.py"), "--mode", "precommit"]
    if work_root != REPO_ROOT:
        cmd.extend(["--root", str(work_root)])
    cmd.extend(["--files", *files])
    p = run(cmd, T_SHORT)
    return p.returncode == 0, combined(p)


# --------------------------------------------------------------------------
# git index snapshot for --staged tamper resistance
# --------------------------------------------------------------------------

def git_staged() -> list[str]:
    p = run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"], 30)
    if p.returncode != 0:
        raise SystemExit(f"lint_runner: git diff --cached failed:\n{combined(p)}")
    return [f for f in p.stdout.split("\0") if f]


def working_tree_diverges_from_index(files: list[str], check_src: bool) -> bool:
    targets = list(files)
    if check_src:
        targets.append("src")
    p = run(["git", "diff", "--name-only", "-z", "--", *targets], 30)
    if p.returncode != 0:
        raise SystemExit(f"lint_runner: git diff failed:\n{combined(p)}")
    if p.stdout:
        return True
    if check_src:
        u = run(["git", "ls-files", "--others", "--exclude-standard", "-z", "--", "src"], 30)
        if u.returncode != 0:
            raise SystemExit(f"lint_runner: git ls-files failed:\n{combined(u)}")
        if any(f.endswith(".zig") for f in u.stdout.split("\0") if f):
            return True
    return False


@contextlib.contextmanager
def staged_work_root(files: list[str], check_src: bool):
    if not working_tree_diverges_from_index(files, check_src):
        yield REPO_ROOT
        return
    with tempfile.TemporaryDirectory(prefix="ttla-staged-") as tmp:
        prefix = tmp + os.sep
        p = run(["git", "checkout-index", "--all", f"--prefix={prefix}"], T_SHORT)
        if p.returncode != 0:
            raise SystemExit(f"lint_runner: git checkout-index failed:\n{combined(p)}")
        yield Path(tmp)


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------

def normalize(files: list[str], work_root: Path) -> list[str]:
    out = []
    for f in files:
        p = Path(f)
        if p.is_absolute():
            try:
                p = p.relative_to(REPO_ROOT)
            except ValueError:
                raise SystemExit(f"lint_runner: file outside repo: {f}")
        if not (work_root / p).is_file():
            raise SystemExit(f"lint_runner: no such file: {f}")
        out.append(p.as_posix())
    return out


def print_summary(results: list[ToolResult], wall_ms: int) -> int:
    print("\n-- tool summary --")
    for r in results:
        print(f"  {'ok  ' if r.ok else 'FAIL'} {r.name:<18}{r.ms:>7} ms")
    print(f"  wall {wall_ms} ms")
    bad = [r.name for r in results if not r.ok]
    if bad:
        print(f"lint_runner: FAILED: {', '.join(bad)}")
        return 1
    print("lint_runner: all clear")
    return 0


def print_warnings(results: list[ToolResult]) -> None:
    for r in results:
        if not r.ok or not r.output:
            continue
        warns = [ln for ln in r.output.splitlines() if ln.startswith("warn ")]
        if not warns:
            continue
        print(f"\n== {r.name} warnings ({len(warns)}) ==")
        for ln in warns[:15]:
            print(f"  {ln}")
        if len(warns) > 15:
            print(f"  ... and {len(warns) - 15} more")


def print_failures(results: list[ToolResult]) -> None:
    for r in results:
        if not r.ok:
            print(f"\n== {r.name} FAILED ==")
            print(r.output or "(no output)")


def mode_precommit(args: argparse.Namespace) -> int:
    raw = git_staged() if args.staged else (args.files or [])
    if not raw:
        print("lint_runner: nothing to check (no staged files)")
        return 0
    check_src = any(f.endswith(".zig") and f.startswith("src/") for f in raw)
    ctx = staged_work_root(raw, check_src) if args.staged else contextlib.nullcontext(REPO_ROOT)
    with ctx as work_root:
        files = normalize(raw, work_root)
        zig = [f for f in files if f.endswith(".zig")]
        src_zig = [f for f in zig if f.startswith("src/")]
        ast = [f for f in files if Path(f).suffix in AST_GREP_EXTS]

        jobs: list[tuple[str, object]] = []
        if ast:
            jobs.append(("ast-grep", lambda: tool_ast_grep_precommit(ast, work_root)))
            jobs.append(("suppression-audit", lambda: tool_suppression_audit(ast, work_root)))
        if zig:
            jobs.append(("zlinter", lambda: tool_zlinter_precommit(zig, work_root)))
            jobs.append(("zwanzig", lambda: tool_zwanzig_precommit(zig, work_root)))
        if src_zig:
            jobs.append(("jscpd-ratchet", lambda: tool_jscpd_precommit(src_zig, work_root)))
        if not jobs:
            print(f"lint_runner: {len(files)} file(s), none applicable to any tool")
            return 0

        start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = [pool.submit(timed, name, fn) for name, fn in jobs]
            results = [f.result() for f in futures]
        print_warnings(results)
        print_failures(results)
        return print_summary(results, int((time.monotonic() - start) * 1000))


def tool_ast_grep_sweep():
    exe = need_tool("ast-grep")
    p = run([exe, "scan", "--json=stream"], T_MED)
    if p.returncode not in (0, 1):
        raise ToolFailure(f"ast-grep exited {p.returncode}:\n{combined(p)}")
    counts: Counter = Counter()
    for ln in p.stdout.splitlines():
        if not ln.strip():
            continue
        try:
            m = json.loads(ln)
        except json.JSONDecodeError as e:
            raise ToolFailure(f"ast-grep: unparsable stream line ({e}): {ln[:200]}")
        counts[(m.get("ruleId", "?"), m.get("severity", "?"))] += 1
    lines = [
        f"  {n:>6}  {sev:<8} {rule}"
        for (rule, sev), n in sorted(counts.items(), key=lambda kv: -kv[1])
    ]
    err_count = sum(n for (_, sev), n in counts.items() if sev == "error")
    if err_count:
        lines.append(f"error-severity matches: {err_count}")
    return err_count == 0, f"{sum(counts.values())} match(es) across {len(counts)} rule(s)\n" + "\n".join(lines)


def tool_zlinter_sweep():
    run_sh = LINT_DIR / "run.sh"
    if not run_sh.is_file():
        raise ToolFailure(f"missing {run_sh}")
    p = run(["sh", str(run_sh), "sweep", "--format", "json"], T_LONG)
    doc = parse_json_blob(p.stdout, "zlinter", p.stderr)
    msgs = zlinter_messages(doc, "messages")
    counts = Counter((m.get("ruleId", "?"), m.get("severity", "?")) for m in msgs)
    sup = Counter(str(m.get("ruleId", "?")) for m in zlinter_messages(doc, "suppressedMessages"))
    lines = [f"{len(msgs)} message(s)"]
    lines += [
        f"  {n:>6}  sev{sev} {rule}"
        for (rule, sev), n in sorted(counts.items(), key=lambda kv: -kv[1])
    ]
    lines.append(f"suppressed messages: {sum(sup.values())}")
    lines += [
        f"  {n:>6}  {rule}{'  <-- NON-SUPPRESSIBLE' if is_non_suppressible(rule) else ''}"
        for rule, n in sorted(sup.items(), key=lambda kv: -kv[1])
    ]
    problems = audit_suppressions(doc, all_rules=False)
    lines += problems
    err_count = sum(1 for m in msgs if m.get("severity") == 2)
    if err_count:
        lines.append(f"error-severity messages: {err_count}")
        lines += [f"  error {fmt_msg(m)}" for m in msgs if m.get("severity") == 2][:25]
    return not problems and err_count == 0, "\n".join(lines)


def tool_zwanzig_sweep():
    targets = ["src", "build.zig"] + sorted(
        p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "tools").glob("*.zig")
    )
    p = run([zwanzig_binary(), "--config", ".zwanzig.json", "--format", "json", *targets], T_LONG)
    if p.returncode not in (0, 1):
        raise ToolFailure(f"zwanzig exited {p.returncode}:\n{combined(p)}")
    doc = parse_json_blob(p.stdout, "zwanzig", p.stderr)
    diags = doc.get("diagnostics")
    if not isinstance(diags, list):
        raise ToolFailure(f"zwanzig JSON has no 'diagnostics' list: keys={sorted(doc)}")
    counts = Counter((d.get("rule", "?"), d.get("severity", "?")) for d in diags)
    lines = [f"{len(diags)} diagnostic(s)"]
    lines += [
        f"  {n:>6}  {sev:<8} {rule}"
        for (rule, sev), n in sorted(counts.items(), key=lambda kv: -kv[1])
    ]
    return True, "\n".join(lines)


def tool_jscpd_sweep():
    p = run([sys.executable, str(HYGIENE / "jscpd_ratchet.py"), "--mode", "sweep"], T_MED)
    return p.returncode == 0, combined(p)


def tool_suppression_sweep():
    files: list[str] = []
    for root_rel in ("src", "tools", "include", "sdk", "site/src"):
        base = REPO_ROOT / root_rel
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.suffix not in AST_GREP_EXTS:
                continue
            rel = p.relative_to(REPO_ROOT).as_posix()
            if any(part in p.parts for part in (".zig-cache", "zig-out", "zig-pkg", "node_modules", "dist")):
                continue
            files.append(rel)
    if (REPO_ROOT / "build.zig").is_file():
        files.append("build.zig")
    ok, out = tool_suppression_audit(sorted(files), REPO_ROOT)
    return ok, (f"scanned {len(files)} file(s): 0 forbidden suppressions" if ok else out)


def tool_ast_clones_sweep():
    run_sh = LINT_DIR / "run.sh"
    if not run_sh.is_file():
        raise ToolFailure(f"missing {run_sh}")
    p = run(["sh", str(run_sh), "ast-clones", "src"], T_MED)
    return p.returncode == 0, combined(p)


def mode_sweep(_args: argparse.Namespace) -> int:
    jobs = [
        ("ast-grep", tool_ast_grep_sweep),
        ("zlinter", tool_zlinter_sweep),
        ("zwanzig", tool_zwanzig_sweep),
        ("jscpd-sweep", tool_jscpd_sweep),
        ("ast-clones", tool_ast_clones_sweep),
        ("suppression-audit", tool_suppression_sweep),
    ]
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(timed, name, fn) for name, fn in jobs]
        results = [f.result() for f in futures]
    for r in results:
        print(f"\n== {r.name} ({'ok' if r.ok else 'FAIL'}, {r.ms} ms) ==")
        print(r.output or "(no output)")
    return print_summary(results, int((time.monotonic() - start) * 1000))


# --------------------------------------------------------------------------
# self-test canaries
# --------------------------------------------------------------------------

CANARY_ZIG = """\
const std = @import("std");
const std_again = @import("std");

pub fn f(x: u32) u32 {
    _ = std_again;
    return x;
    _ = std;
}
"""

CANARY_SNAKE_ZIG = """\
const std = @import("std");

pub fn snake_case_fn(my_val: u32) u32 {
    std.debug.assert(my_val < 100);
    return my_val + 1;
}
"""

CANARY_DUP_T2_ZIG = """\
const std = @import("std");

pub fn alpha(items: []const u64, seed: u64) u64 {
    std.debug.assert(items.len > 0);
    std.debug.assert(seed < 1000);
    var acc: u64 = seed;
    for (items, 0..) |v, idx| {
        const mixed = (v ^ (@as(u64, idx) *% 0x9e3779b97f4a7c15)) +% 17;
        acc = (acc *% 31) ^ (mixed >> 3);
        acc +%= (mixed << 5) ^ v;
    }
    return acc ^ seed;
}

pub fn beta(values: []const u64, init_v: u64) u64 {
    std.debug.assert(values.len > 0);
    std.debug.assert(init_v < 2048);
    var total: u64 = init_v;
    for (values, 0..) |elem, pos| {
        const scrambled = (elem ^ (@as(u64, pos) *% 0x517cc1b727220a95)) +% 41;
        total = (total *% 63) ^ (scrambled >> 4);
        total +%= (scrambled << 2) ^ elem;
    }
    return total ^ init_v;
}
"""


def tool_ast_grep_selftest():
    exe = need_tool("ast-grep")
    p = run([exe, "test", "--skip-snapshot-tests"], T_MED)
    return p.returncode == 0, combined(p)


def check_file_length_pins() -> str | None:
    rule_path = LINT_DIR / "rules" / "tiger_file_length.zig"
    text = rule_path.read_text(encoding="utf-8")
    table_start = text.find("pub const legacy_limits =")
    if table_start < 0:
        return f"missing legacy_limits table in {rule_path}"
    missing = [
        m.group(1)
        for m in re.finditer(r'\.path\s*=\s*"([^"]+)"', text[table_start:])
        if not (REPO_ROOT / m.group(1)).is_file()
    ]
    if missing:
        return "stale legacy_limits pins for deleted files: " + ", ".join(missing)
    return None


def tool_lint_zig_tests():
    if not LINT_DIR.is_dir():
        raise ToolFailure(f"{LINT_DIR} does not exist")
    pin_err = check_file_length_pins()
    if pin_err:
        return False, pin_err
    zig = need_tool("zig")
    p = run([zig, "build", "test", "install"], T_LONG, cwd=LINT_DIR)
    return p.returncode == 0, combined(p)


def tool_zwanzig_canary():
    exe = zwanzig_binary()
    with tempfile.TemporaryDirectory(prefix="zwanzig-canary-") as tmp:
        f1 = Path(tmp) / "canary.zig"
        f2 = Path(tmp) / "clean.zig"
        f1.write_text(CANARY_ZIG, encoding="utf-8")
        f2.write_text(CANARY_SNAKE_ZIG, encoding="utf-8")
        # Single-file (--config) path
        p1 = run([exe, "--config", ".zwanzig.precommit.json", "--format", "json", str(f1)], T_SHORT)
        if p1.returncode != 1:
            return False, f"single-file canary should exit 1, got {p1.returncode}:\n{combined(p1)}"
        doc1 = parse_json_blob(p1.stdout, "zwanzig single-file canary", p1.stderr)
        rules1 = {d.get("rule") for d in doc1.get("diagnostics", [])}
        missing1 = {"dupe-import", "unreachable-code"} - rules1
        if missing1:
            return False, f"single-file canary missed {sorted(missing1)} (got {sorted(rules1)})"

        # Multi-file (--do) path: must catch dupe-import/unreachable-code AND NOT fire identifier-style
        cfg = json.loads((REPO_ROOT / ".zwanzig.precommit.json").read_text(encoding="utf-8"))
        do_rules = [r for r in cfg.get("enabled_rules", []) if r != "unused-decl"]
        cmd = [exe, "--format", "json"]
        for r in do_rules:
            cmd.extend(["--do", r])
        cmd.extend([str(f1), str(f2)])
        p2 = run(cmd, T_SHORT)
        if p2.returncode != 1:
            return False, f"multi-file canary should exit 1, got {p2.returncode}:\n{combined(p2)}"
        doc2 = parse_json_blob(p2.stdout, "zwanzig multi-file canary", p2.stderr)
        rules2 = {d.get("rule") for d in doc2.get("diagnostics", [])}
        missing2 = {"dupe-import", "unreachable-code"} - rules2
        if missing2:
            return False, f"multi-file canary missed {sorted(missing2)} (got {sorted(rules2)})"
        if "identifier-style" in rules2 or "unused-decl" in rules2:
            return False, f"multi-file canary leaked disabled rule: {sorted(rules2)}"
    return True, f"single+multi ok: {sorted(rules2)}"


def tool_suppression_canary():
    ag_tok = "ast-grep-" + "ignore"
    zw_tok = "zwanzig-" + "disable"
    zl_tok = "zlinter-" + "disable"
    with tempfile.TemporaryDirectory(prefix="suppress-canary-") as tmp:
        root = Path(tmp)
        (root / "build.zig").write_text(
            'const std = @import("std");\npub fn build(_: *std.Build) void {}\n',
            encoding="utf-8",
        )
        (root / "bad_ag.zig").write_text(f"// {ag_tok}\npub fn f() void {{}}\n", encoding="utf-8")
        (root / "bad_py.py").write_text(f"# {ag_tok}\nx = 1\n", encoding="utf-8")
        (root / "bad_zw.zig").write_text(f"// {zw_tok}: dupe-import, - ok\npub fn f() void {{}}\n", encoding="utf-8")
        (root / "ok.zig").write_text(f"// {zw_tok}: integer-overflow\npub fn f() void {{}}\n", encoding="utf-8")
        (root / "bad_doc.zig").write_text(
            f"/// {zl_tok}\npub fn f(x: u32) u32 {{\n    return x;\n}}\n",
            encoding="utf-8",
        )

        ok_bad, out_bad = tool_suppression_audit(["bad_ag.zig", "bad_py.py", "bad_zw.zig"], root)
        if ok_bad or len(out_bad.splitlines()) != 3:
            return False, f"suppression audit should flag all 3 bad files, got ok={ok_bad}:\n{out_bad}"
        ok_good, out_good = tool_suppression_audit(["ok.zig"], root)
        if not ok_good:
            return False, f"suppression audit false-positived on ok.zig:\n{out_good}"

        # Also prove zlinter-precommit catches doc-comment suppression bypass
        ok_zl, out_zl = tool_zlinter_precommit(["bad_doc.zig"], root)
        if ok_zl or "tiger_disable_guard" not in out_zl:
            return False, f"zlinter did not reject doc-comment disable:\n{out_zl}"
    return True, "rejected ast-grep/zwanzig/doc-zlinter bypasses, allowed non-precommit zwanzig"


def tool_jscpd_canary():
    with tempfile.TemporaryDirectory(prefix="jscpd-canary-") as tmp:
        root = Path(tmp)
        (root / "src").mkdir()
        (root / "tools" / "hygiene").mkdir(parents=True)
        (root / "src" / "dup.zig").write_text(CANARY_DUP_T2_ZIG, encoding="utf-8")
        baseline = root / "tools" / "hygiene" / "jscpd-baseline.json"
        baseline.write_text(
            json.dumps({"version": 2, "fingerprints": {}}),
            encoding="utf-8",
        )
        companion = root / "tools" / "hygiene" / "hygiene-baseline.json"
        companion.write_text(
            json.dumps({
                "version": 2,
                "total_dup_lines": 0,
                "per_file_unique_dup": {},
                "t2_precommit_dup_lines": 0,
                "t2_precommit_per_file_unique_dup": {},
            }),
            encoding="utf-8",
        )
        p = run(
            [
                sys.executable,
                str(HYGIENE / "jscpd_ratchet.py"),
                "--mode",
                "precommit",
                "--root",
                str(root),
                "--baseline",
                str(baseline),
                "--files",
                "src/dup.zig",
            ],
            T_SHORT,
        )
        out = combined(p)
        if p.returncode != 1 or "[T2-renamed]" not in out:
            return False, f"jscpd canary should fail with [T2-renamed], got rc={p.returncode}:\n{out}"

        # Clean file (>100 tokens, no clones) must pass with rc=0
        clean_src = CANARY_DUP_T2_ZIG.split("pub fn beta")[0] + (
            "pub fn gamma(a: i64, b: i64, c: i64) i64 {\n"
            "    if (a == 0) return b - c;\n"
            "    if (b == 0) return a + c;\n"
            "    var out: i64 = a *% b;\n"
            "    if (c > 0) {\n"
            "        out += @divTrunc(out, c);\n"
            "    } else if (c < 0) {\n"
            "        out -= c *% 2;\n"
            "    }\n"
            "    return out;\n"
            "}\n"
        )
        (root / "src" / "dup.zig").write_text(clean_src, encoding="utf-8")
        p_ok = run(
            [
                sys.executable,
                str(HYGIENE / "jscpd_ratchet.py"),
                "--mode",
                "precommit",
                "--root",
                str(root),
                "--baseline",
                str(baseline),
                "--files",
                "src/dup.zig",
            ],
            T_SHORT,
        )
        if p_ok.returncode != 0:
            return False, f"jscpd canary clean file failed (rc={p_ok.returncode}):\n{combined(p_ok)}"
    return True, "rejected renamed-var+literal T2 clone and passed clean file"


def mode_self_test(_args: argparse.Namespace) -> int:
    def zlinter_then_suppression():
        # Run zig build test+install before invoking zlinter-precommit so both never
        # race on tools/lint/.zig-cache on a cold checkout or after a rule edit.
        r_tests = timed("zlinter tests", tool_lint_zig_tests)
        if not r_tests.ok:
            return [r_tests, ToolResult("suppression canary", False, 0, "skipped: zlinter tests failed")]
        return [r_tests, timed("suppression canary", tool_suppression_canary)]

    jobs = [
        ("ast-grep test", lambda: [timed("ast-grep test", tool_ast_grep_selftest)]),
        ("zlinter+suppress", zlinter_then_suppression),
        ("zwanzig canary", lambda: [timed("zwanzig canary", tool_zwanzig_canary)]),
        ("jscpd canary", lambda: [timed("jscpd canary", tool_jscpd_canary)]),
    ]
    start = time.monotonic()
    results: list[ToolResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(fn) for _, fn in jobs]
        for f in futures:
            results.extend(f.result())
    for r in results:
        if r.ok and r.output:
            print(f"[{r.name}] {r.output.splitlines()[-1]}")
    print_failures(results)
    return print_summary(results, int((time.monotonic() - start) * 1000))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=("precommit", "sweep", "self-test"))
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--staged", action="store_true", help="precommit: use git staged files")
    group.add_argument("--files", nargs="*", default=None, help="precommit: explicit files")
    args = ap.parse_args(argv)
    if args.mode != "precommit" and (args.staged or args.files is not None):
        ap.error("--staged/--files only apply to --mode precommit")
    if args.mode == "precommit" and not args.staged and args.files is None:
        ap.error("--mode precommit needs --staged or --files")
    os.chdir(REPO_ROOT)
    return {"precommit": mode_precommit, "sweep": mode_sweep, "self-test": mode_self_test}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
