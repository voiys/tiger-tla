#!/usr/bin/env python3
"""Curated, license-clean TLA+ example & benchmark harvester."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

WORK = Path("/home/user/bench_work")
REPOS = WORK / "repos"
FAST_SEED = WORK / "fast_suite_seed"
OUT = WORK / "harvested_examples"

SUITE2_DIRS = [
    "lamport_mutex",
    "barriers",
    "PaxosHowToWinATuringAward",
    "LoopInvariance",
    "Disruptor",
    "transaction_commit",
    "ewd998",
    "btree",
    "SimplifiedFastPaxos",
    "SpanningTree",
    "cf1s-folklore",
    "dag-consensus",
]

COMPETITOR_SOURCES = [
    ("everystate", "https://github.com/mattzcarey/everystate", "MIT",
     ["examples", "skills/formal-verification", "test/conform", "test/liveness", "test/pcal", "test/community"]),
    ("fasttlc", "https://github.com/danialhasan/fasttlc", "MIT",
     ["examples", "benchmarks/ci_suite", "benchmarks/adversarial_redteam", "benchmarks/models", "test/regress"]),
    ("tla-next", "https://github.com/erdos-ai/tla-next", "MIT",
     ["benchmarks", "tests/fixtures"]),
    ("warpspec", "https://github.com/praveenperera/warpspec", "Apache-2.0",
     ["specs", "skills"]),
    ("irontla", "https://github.com/miolini/irontla", "BSD-2-Clause",
     ["tests/fixtures"]),
    ("tlx", "https://github.com/tlaplus-x/tlx", "MIT",
     ["bench", "corpus", "proofs", "tests/specs"]),
    ("manyan", "https://github.com/soasme/manyan", "MIT",
     ["examples", "bench", "tests/tla", "tests/ref"]),
    ("diodor", "https://github.com/enode/diodor", "MIT",
     ["benchmarks", "verification"]),
    ("fabracht-tla-rs", "https://github.com/fabracht/tla-rs", "Apache-2.0",
     ["examples", "test_cases/benchmark", "test_cases/demo", "test_cases/official", "test_cases/should_pass", "test_cases/should_violate"]),
    ("statehound", "https://github.com/allthingssecurity/statehound", "Apache-2.0",
     ["examples"]),
    ("kripke", "https://github.com/jrobhoward/kripke", "Apache-2.0",
     ["examples", "tests/specs"]),
    ("bbcvc-tla-rs", "https://github.com/bbcvc/tla-rs", "MIT",
     ["playground"]),
    ("taehoon-tla-rs", "https://github.com/taehoon1lee/tla-rs", "MIT",
     ["tools/pgo_train"]),
    ("tlago", "https://github.com/glycerine/tlago", "MIT",
     ["examples", "test_vectors/TLAiBench", "tlc/test_vectors/models"]),
    ("tla-go", "https://github.com/upamune/tla-go", "MIT",
     ["examples"]),
    ("tla-lean", "https://github.com/alok/tla-lean", "Apache-2.0",
     ["bench/specs", "Tests/fixtures"]),
    ("moon-tla", "https://github.com/Sam-Hui-dot/moon-tla", "Apache-2.0",
     ["demo/specs"]),
]

NEGATIVE_PATTERNS = (
    "syntax_err", "syntaxerr", "parse_err", "parseerr", "sany_err",
    "invalid_syntax", "bad_syntax", "fail_parse", "lex_err", "broken_parse",
)

MAX_BYTES = 512 * 1024


def git_sha(repo_dir: Path) -> str:
    if not (repo_dir / ".git").exists():
        return "unknown"
    r = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def norm_bytes(p: Path) -> bytes:
    txt = p.read_bytes().decode("utf-8", errors="replace")
    lines = [ln.rstrip() for ln in txt.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return ("\n".join(lines).strip() + "\n").encode("utf-8")


def sha256_pair(tla_path: Path | None, cfg_path: Path | None) -> str:
    h = hashlib.sha256()
    if tla_path and tla_path.exists():
        h.update(b"TLA:")
        h.update(norm_bytes(tla_path))
    if cfg_path and cfg_path.exists():
        h.update(b"\nCFG:")
        h.update(norm_bytes(cfg_path))
    return h.hexdigest()


def is_negative(path: Path) -> bool:
    low = "/".join(path.parts).lower()
    return any(pat in low for pat in NEGATIVE_PATTERNS)


def pair_tla_for_cfg(cfg_path: Path, folder_tlas: dict[str, Path]) -> Path | None:
    stem = cfg_path.stem
    if stem in folder_tlas:
        return folder_tlas[stem]
    for alias in ("EWD998", "SpanTree", "SpanTreeTest", "FastPaxos", "Paxos", "PaxosCommit"):
        if stem.startswith(alias) and alias in folder_tlas:
            return folder_tlas[alias]
    non_aux = [p for k, p in folder_tlas.items() if not k.endswith(("_proof", "_anim", "_stats"))]
    if len(non_aux) == 1:
        return non_aux[0]
    if len(folder_tlas) == 1:
        return next(iter(folder_tlas.values()))
    return None


def copy_file(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    seen_hashes: dict[str, str] = {}
    unique_specs = []
    aliases = []
    notices = []

    # 1. fast-suite/
    fast_cnt = 0
    fast_dst = OUT / "fast-suite"
    for model_dir in sorted(FAST_SEED.iterdir()):
        if not model_dir.is_dir():
            continue
        for f in sorted(model_dir.iterdir()):
            if f.is_file() and f.suffix in (".tla", ".cfg") and f.stat().st_size <= MAX_BYTES:
                copy_file(f, fast_dst / model_dir.name / f.name)
        tla = model_dir / f"{model_dir.name}.tla"
        cfg = model_dir / f"{model_dir.name}.cfg"
        if tla.exists() and cfg.exists():
            h = sha256_pair(tla, cfg)
            rel = f"fast-suite/{model_dir.name}/{cfg.name}"
            seen_hashes[h] = rel
            unique_specs.append({
                "id": rel,
                "source": "fast-suite (danialhasan/formal-verification)",
                "tla": f"fast-suite/{model_dir.name}/{tla.name}",
                "cfg": rel,
                "sha256": h,
            })
            fast_cnt += 1
    notices.append({
        "name": "fast-suite (everystate / formal-verification models)",
        "url": "https://github.com/danialhasan/formal-verification",
        "sha": "local-mit-seed",
        "license": "MIT",
        "kept": fast_cnt,
        "deduped": 0,
        "note": "Suite 1 core benchmark specs",
    })

    # 2. community-modules/ (tlaplus/CommunityModules + MIT theorem/TLAPS helpers from everystate/lib)
    cm_src = REPOS / "CommunityModules" / "modules"
    es_lib = REPOS / "everystate" / "lib"
    cm_dst = OUT / "community-modules"
    cm_files = 0
    seen_cm = set()
    for src_dir in (cm_src, es_lib):
        if not src_dir.exists():
            continue
        for f in sorted(src_dir.glob("*.tla")):
            if f.name not in seen_cm and f.is_file() and f.stat().st_size <= MAX_BYTES:
                copy_file(f, cm_dst / f.name)
                seen_cm.add(f.name)
                cm_files += 1
    notices.append({
        "name": "tlaplus/CommunityModules (+ everystate/lib TLAPS)",
        "url": "https://github.com/tlaplus/CommunityModules",
        "sha": git_sha(REPOS / "CommunityModules"),
        "license": "MIT",
        "kept": cm_files,
        "deduped": 0,
        "note": f"{cm_files} library .tla modules incl. TLAPS.tla (passed via -DTLA-Library)",
    })

    # 3. tlaplus-examples/
    ex_root = REPOS / "tlaplus-Examples" / "specifications"
    ex_dst = OUT / "tlaplus-examples"
    ex_cnt = 0
    for sd in SUITE2_DIRS:
        sdir = ex_root / sd
        if not sdir.exists():
            continue
        tlas = {p.stem: p for p in sdir.glob("*.tla") if p.is_file() and p.stat().st_size <= MAX_BYTES}
        cfgs = sorted([p for p in sdir.glob("*.cfg") if p.is_file() and p.stat().st_size <= MAX_BYTES])
        for p in sorted(sdir.iterdir()):
            if p.is_file() and p.suffix in (".tla", ".cfg") and p.stat().st_size <= MAX_BYTES:
                copy_file(p, ex_dst / sd / p.name)
        for cfg in cfgs:
            tla = pair_tla_for_cfg(cfg, tlas)
            if tla:
                h = sha256_pair(tla, cfg)
                rel_cfg = f"tlaplus-examples/{sd}/{cfg.name}"
                rel_tla = f"tlaplus-examples/{sd}/{tla.name}"
                if h not in seen_hashes:
                    seen_hashes[h] = rel_cfg
                unique_specs.append({
                    "id": rel_cfg,
                    "source": "tlaplus/Examples",
                    "tla": rel_tla,
                    "cfg": rel_cfg,
                    "sha256": h,
                })
                ex_cnt += 1
    notices.append({
        "name": "tlaplus/Examples",
        "url": "https://github.com/tlaplus/Examples",
        "sha": git_sha(REPOS / "tlaplus-Examples"),
        "license": "MIT",
        "kept": ex_cnt,
        "deduped": 0,
        "note": "Suite 2 real-world benchmark directories",
    })

    # 4. competitors/
    for slug, url, lic, subdirs in COMPETITOR_SOURCES:
        repo_dir = REPOS / slug
        sha = git_sha(repo_dir)
        kept = 0
        deduped = 0
        files_copied = set()
        dir_files: dict[Path, list[Path]] = {}
        for sd in subdirs:
            root = repo_dir / sd
            if not root.exists():
                continue
            for f in sorted(root.rglob("*")):
                if not f.is_file() or f.suffix not in (".tla", ".cfg"):
                    continue
                if f.stat().st_size > MAX_BYTES or is_negative(f):
                    continue
                if any(part.startswith(".") or part in ("target", "node_modules", "results") for part in f.relative_to(repo_dir).parts):
                    continue
                dir_files.setdefault(f.parent, []).append(f)

        for d, flist in sorted(dir_files.items()):
            rel_dir = d.relative_to(repo_dir)
            tlas = {p.stem: p for p in flist if p.suffix == ".tla"}
            cfgs = [p for p in flist if p.suffix == ".cfg"]
            kept_in_dir = False

            if cfgs:
                for cfg in cfgs:
                    tla = pair_tla_for_cfg(cfg, tlas)
                    if not tla:
                        continue
                    h = sha256_pair(tla, cfg)
                    rel_cfg = f"competitors/{slug}/{rel_dir}/{cfg.name}"
                    rel_tla = f"competitors/{slug}/{rel_dir}/{tla.name}"
                    if h in seen_hashes:
                        deduped += 1
                        aliases.append({"duplicate": rel_cfg, "canonical": seen_hashes[h], "source": slug})
                        continue
                    seen_hashes[h] = rel_cfg
                    copy_file(cfg, OUT / rel_cfg)
                    files_copied.add(cfg)
                    unique_specs.append({"id": rel_cfg, "source": slug, "tla": rel_tla, "cfg": rel_cfg, "sha256": h})
                    kept += 1
                    kept_in_dir = True
                if kept_in_dir:
                    for tla in tlas.values():
                        if tla not in files_copied:
                            rel_tla = f"competitors/{slug}/{rel_dir}/{tla.name}"
                            copy_file(tla, OUT / rel_tla)
                            files_copied.add(tla)
            else:
                for tla in sorted(tlas.values()):
                    h = sha256_pair(tla, None)
                    rel_tla = f"competitors/{slug}/{rel_dir}/{tla.name}"
                    if h in seen_hashes:
                        deduped += 1
                        aliases.append({"duplicate": rel_tla, "canonical": seen_hashes[h], "source": slug})
                        continue
                    seen_hashes[h] = rel_tla
                    copy_file(tla, OUT / rel_tla)
                    files_copied.add(tla)
                    unique_specs.append({"id": rel_tla, "source": slug, "tla": rel_tla, "cfg": None, "sha256": h})
                    kept += 1

        notices.append({"name": slug, "url": url, "sha": sha, "license": lic, "kept": kept, "deduped": deduped})

    all_files = [p for p in OUT.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in all_files)

    manifest = {
        "total_unique_specs": len(unique_specs),
        "total_deduped_aliases": len(aliases),
        "total_files": len(all_files),
        "total_bytes": total_bytes,
        "sources": notices,
        "specs": unique_specs,
        "aliases": aliases,
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")

    lines = [
        "# Third-Party Notices for `examples/`",
        "",
        "All specifications under `examples/` originate from open-source TLA+ repositories and benchmark suites released under permissive licenses (`MIT`, `Apache-2.0`, or `BSD-2-Clause`) compatible with `tiger-tla`'s `MIT` license.",
        "",
        "> **Explicit exclusion:** [`zoratu/tlaplusplus`](https://github.com/zoratu/tlaplusplus) (`GPL-3.0`) and closed-source [`alabsystems/ty`](https://github.com/alabsystems/ty) (`PolyForm Noncommercial`) were intentionally **excluded** from `examples/` to preserve strict `MIT` license compatibility.",
        "",
        "| Source | License | Commit SHA | Unique Specs Kept | Deduplicated | Notes |",
        "|---|---|---|---:|---:|---|",
    ]
    for n in notices:
        sha_short = n["sha"][:10] if n["sha"] != "local-mit-seed" else n["sha"]
        note = n.get("note", "")
        lines.append(f"| [{n['name']}]({n['url']}) | `{n['license']}` | `{sha_short}` | {n['kept']} | {n['deduped']} | {note} |")
    lines.append("")
    (OUT / "THIRD_PARTY_NOTICES.md").write_text("\n".join(lines))

    print(f"Harvested {len(unique_specs)} unique specs ({len(aliases)} aliases deduped), {len(all_files)} files, {total_bytes/1024:.1f} KB ({total_bytes/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
