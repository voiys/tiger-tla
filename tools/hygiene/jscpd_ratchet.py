#!/usr/bin/env python3
"""Duplication ratchet + aggressive sweep report built on jscpd (stdlib only).

Modes
  --mode precommit [--files f ...] [--baseline B] [--root R]
        Refactor-safe dual ratchet over `src/` running Type-1 (exact) AND
        Type-2 (`--ignore-identifiers=consistent --ignore-literals`, import
        blocks filtered) in parallel. Passes only if neither total nor any
        target file's unique duplicated-line count grew.
  --mode sweep [--baseline B] [--json-out P]
        Prod-only (test blocks blanked, line numbers preserved) Type-1 +
        aggressive Type-3-med (`-l 7 -k 60 --ignore-identifiers=consistent
        --ignore-literals --max-gap-lines 5`) clone report with ROI targets,
        N-way clusters, bloat hotspots, plus non-Zig AST `--similarity=0.75`
        over `sdk/`, `tools/`, `include/`, and `site/src/`.
  --update-baseline [--baseline B]
        Rewrite the jscpd baseline (B) and companion hygiene-baseline.json
        from the current tree.

Everything fails loud: missing baseline, missing jscpd, unexpected jscpd exit,
unresolvable clone file names, timeouts.
"""
from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = "src"
DEFAULT_BASELINE = REPO_ROOT / "tools" / "hygiene" / "jscpd-baseline.json"
COMPANION_NAME = "hygiene-baseline.json"
UPDATE_HINT = "python3 tools/hygiene/jscpd_ratchet.py --update-baseline"

JSCPD_BASE = [
    "--format", "zig",
    "--max-size", "10mb",
    "--max-lines", "100000",
    "--fail-on-empty",
]
JSCPD_PRECOMMIT_T1 = [*JSCPD_BASE, "-l", "10", "-k", "100"]
JSCPD_PRECOMMIT_T2 = [
    *JSCPD_BASE, "-l", "10", "-k", "100",
    "--ignore-identifiers=consistent", "--ignore-literals",
]
JSCPD_SWEEP_T3 = [
    *JSCPD_BASE, "-l", "7", "-k", "60",
    "--ignore-identifiers=consistent", "--ignore-literals",
    "--max-gap-lines", "5",
]
NON_ZIG_DIRS = ("sdk", "tools", "include", "site/src")
NON_ZIG_IGNORE = (
    "**/node_modules/**,**/dist/**,**/.zig-cache/**,**/zig-out/**,"
    "**/tools/lint/**,**/*.gen.ts"
)
JSCPD_TIMEOUT_S = 60

T2_MIN_TOKENS_PER_LINE = 4.5
IMPORT_LINE_RATIO_MAX = 0.75
BIG_FILE_PROD_LOC = 2000
DEEP_NEST = 5  # brace nesting inside a function body (body braces themselves are depth 0)
DEEP_FN_WEIGHT = 20
MAX_LISTED = 25
TOP_PAIRS = 15
TOP_CLUSTERS = 12
TOP_HOTSPOTS = 10


def die(msg: str) -> "NoReturn":  # type: ignore[name-defined]  # noqa: F821
    print(f"jscpd_ratchet: ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------
# jscpd plumbing
# --------------------------------------------------------------------------

def jscpd_bin() -> str:
    found = shutil.which("jscpd")
    if not found:
        die("jscpd not found on PATH (expected the mise-pinned jscpd 5.4.3)")
    return found


def run_jscpd_cmd(
    flags: list[str],
    scan_paths: list[str],
    out_dir: Path,
    cwd: Path = REPO_ROOT,
) -> dict:
    cmd = [
        jscpd_bin(), *flags, "--silent", "--no-tips", "--reporters", "json",
        "--output", str(out_dir), *scan_paths,
    ]
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=JSCPD_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        die(f"jscpd timed out after {JSCPD_TIMEOUT_S}s: {' '.join(cmd)}")
    if proc.returncode != 0:
        die(f"jscpd exited {proc.returncode}: {' '.join(cmd)}\n{proc.stdout}{proc.stderr}")
    report = out_dir / "jscpd-report.json"
    if not report.is_file():
        die(f"jscpd produced no report at {report}\n{proc.stdout}{proc.stderr}")
    return json.loads(report.read_text(encoding="utf-8"))


class Hit:
    """One clone, normalized so (f1,s1) <= (f2,s2); file names are repo-relative."""
    __slots__ = ("f1", "s1", "e1", "f2", "s2", "e2", "lines", "tokens", "is_new")

    def __init__(self, f1, s1, e1, f2, s2, e2, lines, tokens, is_new):
        if (f1, s1) > (f2, s2):
            f1, s1, e1, f2, s2, e2 = f2, s2, e2, f1, s1, e1
        self.f1, self.s1, self.e1 = f1, s1, e1
        self.f2, self.s2, self.e2 = f2, s2, e2
        self.lines, self.tokens, self.is_new = lines, tokens, is_new

    def fmt(self) -> str:
        return (
            f"{self.f1}:{self.s1}-{self.e1} <-> {self.f2}:{self.s2}-{self.e2} "
            f"({self.lines} lines, {self.tokens} tokens)"
        )

    def touches(self, files: set[str]) -> bool:
        return self.f1 in files or self.f2 in files


def hits_from_report(report: dict, scan_root: Path | None) -> list[Hit]:
    """jscpd names are relative to the scanned dir; re-root them under `src/`."""
    out: list[Hit] = []
    for d in report["duplicates"]:
        names = []
        for side in ("firstFile", "secondFile"):
            rel = f"{SRC_DIR}/{d[side]['name']}"
            if scan_root is not None and not (scan_root / d[side]["name"]).is_file():
                die(f"jscpd reported unknown file {d[side]['name']!r} (scan root {scan_root})")
            if scan_root is None and not (REPO_ROOT / rel).is_file():
                die(f"jscpd reported unknown file {rel!r}")
            names.append(rel)
        a, b = d["firstFile"], d["secondFile"]
        out.append(Hit(
            names[0], a["start"], a["end"], names[1], b["start"], b["end"],
            d["lines"], d["tokens"], bool(d.get("isNew", False)),
        ))
    return out


def union_len(spans: list[tuple[int, int]]) -> int:
    total = 0
    cur_s = cur_e = None
    for s, e in sorted(spans):
        if cur_e is None or s > cur_e + 1:
            if cur_e is not None:
                total += cur_e - cur_s + 1
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s + 1
    return total


def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def per_file_unique(hits: list[Hit]) -> dict[str, int]:
    by_file: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for h in hits:
        by_file[h.f1].append((h.s1, h.e1))
        by_file[h.f2].append((h.s2, h.e2))
    return {f: union_len(sp) for f, sp in sorted(by_file.items())}


def total_unique_lines(hits: list[Hit]) -> int:
    return sum(per_file_unique(hits).values())


# --------------------------------------------------------------------------
# Zig lexing helpers (regex tokenizer: comments/strings/chars skipped)
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<skip>
        //[^\n]*                                              # comments (incl. ///, //!)
      | "(?:[^"\\\n]|\\.)*"                                    # string / @"ident"
      | '(?:[^'\\\n]|\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]+\}|.))'   # char literal
      | \\\\[^\n]*                                             # multiline string line
    )
  | (?P<punct>[{}()\[\];])
  | (?P<kw>\b(?:test|fn)\b)
    """,
    re.VERBOSE,
)
_TEST_HEAD_RE = re.compile(
    r"""(?:\s|//[^\n]*\n)*(?:"(?:[^"\\\n]|\\.)*"|@"(?:[^"\\\n]|\\.)*"|[A-Za-z_][A-Za-z0-9_]*)?(?:\s|//[^\n]*\n)*\{"""
)
_FN_HEAD_RE = re.compile(r"""\s+(?:[A-Za-z_][A-Za-z0-9_]*|@"[^"\n]*")\s*\(""")
_TYPE_LIT_TAIL_RE = re.compile(
    r"(?:\berror|\bstruct|\benum|\bunion|\bopaque)\s*(?:\((?:[^()]|\([^()]*\))*\))?\s*$"
)


class Tok:
    __slots__ = ("kind", "pos")

    def __init__(self, kind: str, pos: int):
        self.kind, self.pos = kind, pos


def tokenize(text: str) -> list[Tok]:
    toks: list[Tok] = []
    for m in _TOKEN_RE.finditer(text):
        if m.lastgroup == "skip":
            continue
        if m.lastgroup == "kw":
            prev = text[m.start() - 1] if m.start() > 0 else ""
            if prev in (".", "@"):
                continue
        toks.append(Tok(m.group(), m.start()))
    return toks


def match_pairs(toks: list[Tok], path: str) -> dict[int, int]:
    """Map token index of every opener to its closer for (), [], {}."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack: list[int] = []
    out: dict[int, int] = {}
    for i, t in enumerate(toks):
        if t.kind in pairs:
            stack.append(i)
        elif t.kind in (")", "]", "}"):
            if not stack or pairs[toks[stack[-1]].kind] != t.kind:
                die(f"{path}: unbalanced {t.kind!r} at offset {t.pos}")
            out[stack.pop()] = i
    if stack:
        die(f"{path}: unclosed {toks[stack[-1]].kind!r} at offset {toks[stack[-1]].pos}")
    return out


def find_test_spans(text: str, toks: list[Tok], pairs: dict[int, int]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    k = 0
    while k < len(toks):
        t = toks[k]
        if t.kind == "test":
            head = _TEST_HEAD_RE.match(text, t.pos + 4)
            if head:
                brace_pos = head.end() - 1
                j = k + 1
                if j < len(toks) and toks[j].kind == "{" and toks[j].pos == brace_pos:
                    close = pairs[j]
                    spans.append((t.pos, toks[close].pos + 1))
                    while k < len(toks) and toks[k].pos < toks[close].pos + 1:
                        k += 1
                    continue
        k += 1
    return spans


def blank_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    parts: list[str] = []
    last = 0
    for s, e in spans:
        parts.append(text[last:s])
        parts.append(re.sub(r"[^\n]", " ", text[s:e]))
        last = e
    parts.append(text[last:])
    return "".join(parts)


def count_loc(text: str) -> int:
    n = 0
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith("//"):
            n += 1
    return n


def is_type_literal_brace(text: str, pos: int) -> bool:
    return _TYPE_LIT_TAIL_RE.search(text[max(0, pos - 48):pos]) is not None


def deep_functions(text: str, toks: list[Tok], pairs: dict[int, int]) -> list[tuple[str, int, int]]:
    """Return (name, start_line, max_brace_depth) for every function with a body."""
    nl = [i for i, c in enumerate(text) if c == "\n"]
    out: list[tuple[str, int, int]] = []
    for k, t in enumerate(toks):
        if t.kind != "fn":
            continue
        head = _FN_HEAD_RE.match(text, t.pos + 2)
        if not head or k + 1 >= len(toks) or toks[k + 1].kind != "(":
            continue
        name = head.group().strip().rstrip("(").strip()
        j = pairs[k + 1] + 1
        depth = 0
        body = None
        while j < len(toks):
            kind = toks[j].kind
            if kind in ("(", "["):
                depth += 1
            elif kind in (")", "]"):
                depth -= 1
            elif kind == ";" and depth == 0:
                break
            elif kind == "{" and depth == 0:
                if is_type_literal_brace(text, toks[j].pos):
                    j = pairs[j]
                else:
                    body = j
                    break
            j += 1
        if body is None:
            continue
        d = mx = 0
        q = body
        while q <= pairs[body]:
            if toks[q].kind == "{":
                if q != body and is_type_literal_brace(text, toks[q].pos):
                    q = pairs[q]
                else:
                    d += 1
                    mx = max(mx, d)
            elif toks[q].kind == "}":
                d -= 1
            q += 1
        out.append((name, bisect.bisect_left(nl, t.pos) + 1, mx - 1))
    return out


# --------------------------------------------------------------------------
# Filtering & clustering
# --------------------------------------------------------------------------

def load_file_lines(root: Path, rel: str, cache: dict[str, list[str]]) -> list[str]:
    if rel not in cache:
        cache[rel] = (root / rel).read_text(encoding="utf-8").splitlines()
    return cache[rel]


def span_is_imports(lines: list[str], start: int, end: int) -> bool:
    code = 0
    imp = 0
    for ln in lines[max(0, start - 1):min(len(lines), end)]:
        s = ln.strip()
        if not s or s.startswith("//"):
            continue
        code += 1
        if "@import(" in s:
            imp += 1
    return code > 0 and (imp / code) >= IMPORT_LINE_RATIO_MAX


def filter_t2(hits: list[Hit], root: Path) -> tuple[list[Hit], int, int, int]:
    kept: list[Hit] = []
    self_overlap = low_density = import_blocks = 0
    line_cache: dict[str, list[str]] = {}
    for h in hits:
        if h.f1 == h.f2 and h.s1 <= h.e2 and h.s2 <= h.e1:
            self_overlap += 1
            continue
        if h.tokens / max(h.lines, 1) < T2_MIN_TOKENS_PER_LINE:
            low_density += 1
            continue
        l1 = load_file_lines(root, h.f1, line_cache)
        l2 = load_file_lines(root, h.f2, line_cache)
        if span_is_imports(l1, h.s1, h.e1) or span_is_imports(l2, h.s2, h.e2):
            import_blocks += 1
            continue
        kept.append(h)
    return kept, self_overlap, low_density, import_blocks


def roi_pairs(hits: list[Hit]) -> list[dict]:
    groups: dict[tuple[str, str], list[Hit]] = defaultdict(list)
    for h in hits:
        groups[(h.f1, h.f2)].append(h)
    rows = []
    for (f1, f2), hs in groups.items():
        u1 = union_len([(h.s1, h.e1) for h in hs])
        u2 = union_len([(h.s2, h.e2) for h in hs])
        big = max(hs, key=lambda h: h.lines)
        rows.append({
            "file1": f1, "file2": f2, "hits": len(hs),
            "unique_side1": u1, "unique_side2": u2, "roi": min(u1, u2),
            "largest": big.fmt(),
        })
    rows.sort(key=lambda r: (-r["roi"], r["file1"], r["file2"]))
    return rows


def clusters(hits: list[Hit]) -> list[dict]:
    spans: dict[tuple[str, int, int], int] = {}
    parent: list[int] = []

    def node(f: str, s: int, e: int) -> int:
        key = (f, s, e)
        if key not in spans:
            spans[key] = len(parent)
            parent.append(len(parent))
        return spans[key]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for h in hits:
        union(node(h.f1, h.s1, h.e1), node(h.f2, h.s2, h.e2))
    by_file: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for (f, s, e), idx in spans.items():
        by_file[f].append((s, e, idx))
    for _, items in by_file.items():
        items.sort()
        for a in range(len(items)):
            sa, ea, ia = items[a]
            for b in range(a + 1, len(items)):
                sb, eb, ib = items[b]
                if sb > ea:
                    break
                overlap = min(ea, eb) - sb + 1
                if overlap * 2 >= min(ea - sa + 1, eb - sb + 1):
                    union(ia, ib)

    members: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    for (f, s, e), idx in spans.items():
        members[find(idx)].append((f, s, e))
    rows = []
    for ms in members.values():
        per_file: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for f, s, e in ms:
            per_file[f].append((s, e))
        regions = [(f, s, e) for f, sp in sorted(per_file.items()) for s, e in merge_spans(sp)]
        if len(regions) < 2:
            continue
        avg = sum(e - s + 1 for _, s, e in regions) / len(regions)
        rows.append({
            "copies": len(regions), "avg_lines": round(avg, 1),
            "score": round(avg * (len(regions) - 1), 1),
            "locations": [f"{f}:{s}-{e}" for f, s, e in regions],
        })
    rows.sort(key=lambda r: (-r["score"], r["locations"][0]))
    return rows


# --------------------------------------------------------------------------
# Sweep analysis
# --------------------------------------------------------------------------

def build_prod_copy(dest_src: Path) -> dict:
    """Write a test-stripped, line-preserving copy of src/ into dest_src."""
    files: dict[str, dict] = {}
    src_root = REPO_ROOT / SRC_DIR
    if not src_root.is_dir():
        die(f"{src_root} does not exist")
    for path in sorted(src_root.rglob("*.zig")):
        rel = path.relative_to(src_root).as_posix()
        with path.open(encoding="utf-8", newline="") as f:
            text = f.read()
        toks = tokenize(text)
        pairs = match_pairs(toks, f"{SRC_DIR}/{rel}")
        spans = find_test_spans(text, toks, pairs)
        stripped = blank_spans(text, spans)
        out_path = dest_src / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as f:
            f.write(stripped)
        if stripped.count("\n") != text.count("\n"):
            die(f"{SRC_DIR}/{rel}: stripping changed the line count")
        s_toks = tokenize(stripped)
        s_pairs = match_pairs(s_toks, f"{SRC_DIR}/{rel}")
        prod = count_loc(stripped)
        files[f"{SRC_DIR}/{rel}"] = {
            "prod_loc": prod,
            "test_loc": count_loc(text) - prod,
            "functions": deep_functions(stripped, s_toks, s_pairs),
        }
    if not files:
        die("no .zig files found under src/")
    return files


def scan_non_zig_similarity(out_dir: Path) -> dict:
    dirs = [d for d in NON_ZIG_DIRS if (REPO_ROOT / d).is_dir()]
    if not dirs:
        return {"clones": 0, "duplicated_lines": 0, "hits": []}
    flags = [
        "--similarity=0.75",
        "--format", "typescript,javascript,python,c",
        "--ignore", NON_ZIG_IGNORE,
        "--max-size", "10mb",
        "--max-lines", "100000",
    ]
    rep = run_jscpd_cmd(flags, dirs, out_dir, cwd=REPO_ROOT)
    hits = []
    for d in rep.get("duplicates", []):
        a, b = d["firstFile"], d["secondFile"]
        hits.append({
            "format": d.get("format", "?"),
            "kind": d.get("kind", "exact"),
            "lines": d.get("lines", 0),
            "tokens": d.get("tokens", 0),
            "a": f"{a['name']}:{a['start']}-{a['end']}",
            "b": f"{b['name']}:{b['start']}-{b['end']}",
        })
    hits.sort(key=lambda h: (-h["lines"], h["a"]))
    tot = rep.get("statistics", {}).get("total", {})
    return {
        "clones": tot.get("clones", len(hits)),
        "duplicated_lines": tot.get("duplicatedLines", 0),
        "hits": hits[:10],
    }


def analyze_sweep() -> dict:
    with tempfile.TemporaryDirectory(prefix="hygiene-sweep-") as tmp:
        tmp_path = Path(tmp)
        prod_src = tmp_path / SRC_DIR
        files = build_prod_copy(prod_src)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            f1 = pool.submit(run_jscpd_cmd, JSCPD_PRECOMMIT_T1, [str(prod_src)], tmp_path / "t1")
            f3 = pool.submit(run_jscpd_cmd, JSCPD_SWEEP_T3, [str(prod_src)], tmp_path / "t3")
            fnz = pool.submit(scan_non_zig_similarity, tmp_path / "nonzig")
            r1, r3, non_zig = f1.result(), f3.result(), fnz.result()
        t3_raw = hits_from_report(r3, prod_src)
        t3_hits, self_overlap, low_density, imp_dropped = filter_t2(t3_raw, tmp_path)

    t3_per_file = per_file_unique(t3_hits)
    prod_loc = sum(v["prod_loc"] for v in files.values())
    test_loc = sum(v["test_loc"] for v in files.values())

    hotspots = []
    for f, v in files.items():
        deep = [fn for fn in v["functions"] if fn[2] >= DEEP_NEST]
        dup = t3_per_file.get(f, 0)
        density = dup / v["prod_loc"] if v["prod_loc"] else 0.0
        big = max(0, v["prod_loc"] - BIG_FILE_PROD_LOC)
        score = dup + DEEP_FN_WEIGHT * len(deep) + big // 10
        if score:
            hotspots.append({
                "file": f, "prod_loc": v["prod_loc"], "t3_dup_lines": dup,
                "t3_density": round(density, 4), "deep_functions": len(deep),
                "deepest": max((d[2] for d in deep), default=0),
                "over_2000": v["prod_loc"] > BIG_FILE_PROD_LOC, "score": score,
            })
    hotspots.sort(key=lambda r: (-r["score"], r["file"]))

    return {
        "prod_loc": prod_loc,
        "test_loc": test_loc,
        "files_over_2000_prod_loc": sorted(
            f for f, v in files.items() if v["prod_loc"] > BIG_FILE_PROD_LOC
        ),
        "deep_functions": sorted(
            ({"file": f, "name": n, "line": ln, "depth": d}
             for f, v in files.items() for n, ln, d in v["functions"] if d >= DEEP_NEST),
            key=lambda r: (-r["depth"], r["file"], r["line"]),
        ),
        "t1_prod_dup_lines": r1["statistics"]["total"]["duplicatedLines"],
        "t1_prod_clones": r1["statistics"]["total"]["clones"],
        "t3_raw_clones": len(t3_raw),
        "t3_self_overlap_dropped": self_overlap,
        "t3_low_density_dropped": low_density,
        "t3_import_blocks_dropped": imp_dropped,
        "t3_dup_lines": sum(t3_per_file.values()),
        "t3_per_file_unique_dup": t3_per_file,
        "pairs": roi_pairs(t3_hits),
        "clusters": clusters(t3_hits),
        "hotspots": hotspots,
        "non_zig_similarity": non_zig,
        "per_file_loc": {
            f: {"prod_loc": v["prod_loc"], "test_loc": v["test_loc"]} for f, v in files.items()
        },
    }


# --------------------------------------------------------------------------
# Baselines & dual T1+T2 precommit scans
# --------------------------------------------------------------------------

def companion_path(baseline: Path) -> Path:
    return baseline.parent / COMPANION_NAME


def load_companion(baseline: Path, require: bool) -> dict | None:
    comp = companion_path(baseline)
    if not baseline.is_file() or not comp.is_file():
        if require:
            missing = [str(p) for p in (baseline, comp) if not p.is_file()]
            die(f"baseline missing ({', '.join(missing)}). Generate it explicitly: {UPDATE_HINT}")
        return None
    return json.loads(comp.read_text(encoding="utf-8"))


def precommit_dual_scan(
    baseline: Path,
    extra_t1: list[str],
    src_dir: str = SRC_DIR,
    root: Path = REPO_ROOT,
) -> tuple[dict, list[Hit], list[Hit]]:
    with tempfile.TemporaryDirectory(prefix="hygiene-pre-") as tmp:
        tp = Path(tmp)
        t1_flags = [*JSCPD_PRECOMMIT_T1, "--baseline", str(baseline), *extra_t1]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(run_jscpd_cmd, t1_flags, [src_dir], tp / "t1", root)
            f2 = pool.submit(run_jscpd_cmd, JSCPD_PRECOMMIT_T2, [src_dir], tp / "t2", root)
            r1, r2 = f1.result(), f2.result()
    t1_hits = hits_from_report(r1, root / src_dir)
    t2_raw = hits_from_report(r2, root / src_dir)
    t2_hits, _, _, _ = filter_t2(t2_raw, root)
    return r1, t1_hits, t2_hits


def cmd_update_baseline(baseline: Path) -> int:
    baseline.parent.mkdir(parents=True, exist_ok=True)
    r1, t1_hits, t2_hits = precommit_dual_scan(baseline, ["--update-baseline"])
    t2_pf = per_file_unique(t2_hits)
    sweep = analyze_sweep()
    comp = {
        "version": 2,
        "total_dup_lines": r1["statistics"]["total"]["duplicatedLines"],
        "per_file_unique_dup": per_file_unique(t1_hits),
        "t2_precommit_dup_lines": sum(t2_pf.values()),
        "t2_precommit_per_file_unique_dup": t2_pf,
        "prod_loc": sweep["prod_loc"],
        "test_loc": sweep["test_loc"],
        "t1_prod_dup_lines": sweep["t1_prod_dup_lines"],
        "t3_dup_lines": sweep["t3_dup_lines"],
    }
    comp_path = companion_path(baseline)
    comp_path.write_text(json.dumps(comp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"baseline written: {baseline}\ncompanion written: {comp_path}\n"
        f"  t1_dup={comp['total_dup_lines']} t2_precommit_dup={comp['t2_precommit_dup_lines']} "
        f"t3_sweep_dup={comp['t3_dup_lines']} prod_loc={comp['prod_loc']} test_loc={comp['test_loc']}"
    )
    return 0


# --------------------------------------------------------------------------
# precommit
# --------------------------------------------------------------------------

def normalize_targets(files: list[str] | None) -> set[str] | None:
    if files is None:
        return None
    out: set[str] = set()
    for f in files:
        p = Path(f)
        if p.is_absolute():
            try:
                p = p.relative_to(REPO_ROOT)
            except ValueError:
                die(f"--files entry outside the repo: {f}")
        s = p.as_posix()
        if s.startswith(f"{SRC_DIR}/") and s.endswith(".zig"):
            out.add(s)
    return out


def check_tier(
    label: str,
    net: int,
    base_net: int,
    cur_pf: dict[str, int],
    base_pf: dict[str, int],
    hits: list[Hit],
    targets: set[str] | None,
) -> tuple[list[str], list[Hit]]:
    check = targets if targets is not None else set(cur_pf) | set(base_pf)
    grown = {
        f: (base_pf.get(f, 0), cur_pf.get(f, 0))
        for f in sorted(check)
        if cur_pf.get(f, 0) > base_pf.get(f, 0)
    }
    problems: list[str] = []
    if net > base_net:
        problems.append(f"[{label}] total duplicated lines grew {base_net} -> {net} (+{net - base_net})")
    for f, (b, c) in grown.items():
        problems.append(f"[{label}] {f}: unique duplicated lines grew {b} -> {c} (+{c - b})")
    if not problems:
        return [], []
    scope = set(grown) if grown else check
    new_hits = [h for h in hits if h.is_new and h.touches(scope)]
    listing = new_hits or [h for h in hits if h.touches(scope)]
    return problems, listing


def cmd_precommit(baseline: Path, files: list[str] | None, root: Path = REPO_ROOT) -> int:
    comp = load_companion(baseline, require=True)
    if "t2_precommit_dup_lines" not in comp or "t2_precommit_per_file_unique_dup" not in comp:
        die(f"outdated companion baseline (missing T2 precommit fields); run: {UPDATE_HINT}")
    targets = normalize_targets(files)
    if targets is not None and not targets:
        print("jscpd-ratchet: no src/**/*.zig targets, nothing to check")
        return 0

    r1, t1_hits, t2_hits = precommit_dual_scan(baseline, [], SRC_DIR, root)
    t1_net = r1["statistics"]["total"]["duplicatedLines"]
    t1_pf = per_file_unique(t1_hits)
    t2_pf = per_file_unique(t2_hits)
    t2_net = sum(t2_pf.values())

    p1, list1 = check_tier(
        "T1-exact", t1_net, comp["total_dup_lines"], t1_pf, comp["per_file_unique_dup"], t1_hits, targets
    )
    p2, list2 = check_tier(
        "T2-renamed", t2_net, comp["t2_precommit_dup_lines"], t2_pf,
        comp["t2_precommit_per_file_unique_dup"], t2_hits, targets,
    )
    problems = p1 + p2
    if problems:
        print("jscpd-ratchet: FAIL")
        for p in problems:
            print(f"  - {p}")
        for tier_label, listing in (("T1-exact", list1), ("T2-renamed", list2)):
            if not listing:
                continue
            print(f"  {tier_label} clones touching target files:")
            ordered = sorted(listing, key=lambda h: (not h.is_new, -h.lines, h.f1, h.s1))
            for h in ordered[:MAX_LISTED]:
                print(f"    {'NEW ' if h.is_new else ''}{h.fmt()}")
            if len(ordered) > MAX_LISTED:
                print(f"    ... +{len(ordered) - MAX_LISTED} more")
        print(
            "  fix: extract the duplicated block into one shared function (or comptime-generic "
            "helper) and call it from every site; do not rename vars/literals to dodge the "
            f"detector. If you removed duplication elsewhere, lock it in with `{UPDATE_HINT}`."
        )
        return 1

    msg = (
        f"jscpd-ratchet: ok (T1 {t1_net} <= {comp['total_dup_lines']}, "
        f"T2 {t2_net} <= {comp['t2_precommit_dup_lines']}"
    )
    if t1_net < comp["total_dup_lines"] or t2_net < comp["t2_precommit_dup_lines"]:
        msg += f"; improved, run `{UPDATE_HINT}` to lock it in"
    print(msg + ")")
    return 0


# --------------------------------------------------------------------------
# sweep report
# --------------------------------------------------------------------------

def trend_line(label: str, now: int, base: int | None) -> str:
    if base is None:
        return f"  {label:<22}{now:>9}{'-':>9}{'-':>9}"
    return f"  {label:<22}{now:>9}{base:>9}{now - base:>+9}"


def cmd_sweep(baseline: Path, json_out: Path | None) -> int:
    sweep = analyze_sweep()
    comp = load_companion(baseline, require=False)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(sweep, indent=2) + "\n", encoding="utf-8")

    print("== jscpd sweep (prod-only: T1 exact + T3-med -l7 -k60 id=cons +lit gap=5) ==")
    if comp is None:
        print(f"!! no baseline at {baseline} (or companion) - trend unavailable; run: {UPDATE_HINT}")
    print(f"  {'metric':<22}{'now':>9}{'base':>9}{'delta':>9}")
    for label, key in (
        ("prod_loc", "prod_loc"),
        ("test_loc", "test_loc"),
        ("t1_prod_dup_lines", "t1_prod_dup_lines"),
        ("t3_dup_lines", "t3_dup_lines"),
    ):
        print(trend_line(label, sweep[key], comp.get(key) if comp else None))
    print(
        f"  t3 raw clones {sweep['t3_raw_clones']}, dropped self-overlap "
        f"{sweep['t3_self_overlap_dropped']}, low-density(<{T2_MIN_TOKENS_PER_LINE} tok/line) "
        f"{sweep['t3_low_density_dropped']}, import-blocks {sweep['t3_import_blocks_dropped']}"
    )
    print(
        f"  files > {BIG_FILE_PROD_LOC} prod LOC: {len(sweep['files_over_2000_prod_loc'])}   "
        f"functions with brace depth >= {DEEP_NEST}: {len(sweep['deep_functions'])}"
    )

    print(f"\nTop {TOP_PAIRS} T3-med consolidation targets (ranked by min unique lines per side)")
    for i, r in enumerate(sweep["pairs"][:TOP_PAIRS], 1):
        kind = "intra-file" if r["file1"] == r["file2"] else "cross-file"
        print(
            f"  {i:>2}. roi={r['roi']:<4} {r['unique_side1']}/{r['unique_side2']} lines, "
            f"{r['hits']} hit(s), {kind}\n      {r['file1']} <-> {r['file2']}\n      largest: {r['largest']}"
        )

    print(f"\nTop {TOP_CLUSTERS} T3-med N-way clone clusters (avg_lines * (copies - 1))")
    for i, r in enumerate(sweep["clusters"][:TOP_CLUSTERS], 1):
        locs = r["locations"]
        shown = ", ".join(locs[:4]) + (f", +{len(locs) - 4} more" if len(locs) > 4 else "")
        print(f"  {i:>2}. score={r['score']:<7} copies={r['copies']} avg={r['avg_lines']} lines\n      {shown}")

    print(f"\nTop {TOP_HOTSPOTS} bloat hotspots (score = t3_dup_lines + {DEEP_FN_WEIGHT}*deep_fns + (prod_loc-2000)/10)")
    print(f"  {'file':<34}{'prod_loc':>9}{'t3_dup':>8}{'dens':>7}{'deepfn':>8}{'maxdep':>8}")
    for r in sweep["hotspots"][:TOP_HOTSPOTS]:
        flag = " >2000" if r["over_2000"] else ""
        print(
            f"  {r['file']:<34}{r['prod_loc']:>9}{r['t3_dup_lines']:>8}"
            f"{r['t3_density']:>7.1%}{r['deep_functions']:>8}{r['deepest']:>8}{flag}"
        )

    nz = sweep["non_zig_similarity"]
    print(
        f"\nNon-Zig AST similarity (--similarity=0.75 across sdk/tools/include/site/src): "
        f"{nz['clones']} clones, {nz['duplicated_lines']} dup lines"
    )
    for h in nz["hits"][:6]:
        print(f"  [{h['format']} {h['kind']}] {h['a']} <-> {h['b']} ({h['lines']}L)")
    return 0


# --------------------------------------------------------------------------

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("precommit", "sweep"))
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.update_baseline == bool(args.mode):
        ap.error("pass exactly one of --mode {precommit,sweep} or --update-baseline")
    if args.files is not None and args.mode != "precommit":
        ap.error("--files is only valid with --mode precommit")
    if args.json_out is not None and args.mode != "sweep":
        ap.error("--json-out is only valid with --mode sweep")

    baseline = args.baseline if args.baseline.is_absolute() else (REPO_ROOT / args.baseline)
    scan_root = args.root if args.root.is_absolute() else (REPO_ROOT / args.root)
    if args.update_baseline:
        return cmd_update_baseline(baseline)
    if args.mode == "precommit":
        return cmd_precommit(baseline, args.files, scan_root)
    return cmd_sweep(baseline, args.json_out)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
