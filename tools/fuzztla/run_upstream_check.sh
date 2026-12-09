#!/usr/bin/env bash
# Differential check of ttla against Java TLC with the upstream FuzzTLA generic checker
# (tlaplus/model-checker-hardening, ADR 0033), using tools/fuzztla/ttla.toml as generic/ttla.toml.
#
#   tools/fuzztla/run_upstream_check.sh --release v0.10.0 --samples 100
#   tools/fuzztla/run_upstream_check.sh --ttla-bin zig-out/bin/ttla --samples 1000 --workdir /tmp/fz
#
# Steps: resolve ttla (local binary, or an official release tarball verified against the release's
# SHA256SUMS.txt), clone or update FuzzTLA, build it (mvn package, JDK 25), stage ttla where
# generic/ttla.toml expects it, probe the exit-status/statistics contract on four fixed modules,
# init a pbt corpus with --generic generic/ttla.toml, set checkers = ["tlc", "generic"], run it,
# export it to SQLite, and print the verdict pairs.
#
# Exit status: 0 when every compared entry agrees (no wrong verdict, no aggregator failure, no ttla
# crash); 1 on any disagreement or a failed contract probe; 2 on a usage or setup error.
# TLC crashes are reported but do not fail the check: FuzzTLA compares no verdict for them.
#
# Needs: bash, git, curl, tar, python3 (>= 3.11, for tomllib and sqlite3), sha256sum or shasum,
# JDK 25 (java and mvn on PATH, or JAVA_HOME/MVN), and a systemd user manager for the per-invocation
# memory limit (or --no-memory-limit).
set -euo pipefail

script_dir=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
toml_src="$script_dir/ttla.toml"

ttla_bin=""
release=""
samples=100
workdir="${TMPDIR:-/tmp}/ttla-fuzztla"
upstream_repo="https://github.com/tlaplus/model-checker-hardening.git"
upstream_rev="origin/main"
max_cpus=""
seed=""
memory_limit=1
rebuild=0
timeout_sec=30
generic_heap_mb=1024

die() { printf 'run_upstream_check: %s\n' "$*" >&2; exit 2; }
log() { printf '==> %s\n' "$*" >&2; }

usage() {
    cat <<'EOF'
usage: run_upstream_check.sh (--ttla-bin PATH | --release vX.Y.Z) [options]

  --ttla-bin PATH       use this ttla executable
  --release vX.Y.Z      download the official release tarball for this host and verify its SHA-256
  --samples N           corpus entries to admit ([workflow] max_entries), default 100
  --workdir DIR         where FuzzTLA, the release and the corpus live, default $TMPDIR/ttla-fuzztla
  --upstream-rev REV    FuzzTLA commit, tag or remote branch to check out, default origin/main
  --upstream-repo URL   FuzzTLA repository, default tlaplus/model-checker-hardening
  --max-cpus N          fuzztla run --max-cpus, default: all processors
  --seed N              [seeds] generator of the new corpus, default: the one init draws
  --timeout-sec N       [workflow.tlc] and [workflow.generic] timeout_sec, default 30
  --generic-heap-mb N   [workflow.generic] max_heap_mb (memory limit per ttla process), default 1024
  --no-memory-limit     set [workflow.generic] max_heap_mb = 0 (hosts without a systemd user manager)
  --rebuild             rebuild target/fuzztla.jar even if it is newer than HEAD
  -h, --help            show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --ttla-bin) ttla_bin=${2:?}; shift 2 ;;
        --release) release=${2:?}; shift 2 ;;
        --samples) samples=${2:?}; shift 2 ;;
        --workdir) workdir=${2:?}; shift 2 ;;
        --upstream-rev) upstream_rev=${2:?}; shift 2 ;;
        --upstream-repo) upstream_repo=${2:?}; shift 2 ;;
        --max-cpus) max_cpus=${2:?}; shift 2 ;;
        --seed) seed=${2:?}; shift 2 ;;
        --timeout-sec) timeout_sec=${2:?}; shift 2 ;;
        --generic-heap-mb) generic_heap_mb=${2:?}; shift 2 ;;
        --no-memory-limit) memory_limit=0; shift ;;
        --rebuild) rebuild=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown argument: $1" ;;
    esac
done

[ -n "$ttla_bin" ] && [ -n "$release" ] && die "pass --ttla-bin or --release, not both"
[ -z "$ttla_bin" ] && [ -z "$release" ] && { usage >&2; die "pass --ttla-bin PATH or --release vX.Y.Z"; }
[[ "$samples" =~ ^[1-9][0-9]*$ ]] || die "--samples must be a positive integer: $samples"
[[ "$timeout_sec" =~ ^[1-9][0-9]*$ ]] || die "--timeout-sec must be a positive integer: $timeout_sec"
[[ "$generic_heap_mb" =~ ^[1-9][0-9]*$ ]] || die "--generic-heap-mb must be a positive integer"
[ -z "$max_cpus" ] || [[ "$max_cpus" =~ ^[1-9][0-9]*$ ]] || die "--max-cpus must be a positive integer"
[ -z "$seed" ] || [[ "$seed" =~ ^[0-9]+$ ]] || die "--seed must be a nonnegative integer"
[ -f "$toml_src" ] || die "missing $toml_src"

for tool in git curl tar python3; do
    command -v "$tool" >/dev/null 2>&1 || die "$tool not found on PATH"
done
python3 -c 'import sys, tomllib, sqlite3; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
    || die "python3 >= 3.11 with tomllib and sqlite3 is required"
if [ -n "${JAVA_HOME:-}" ]; then export PATH="$JAVA_HOME/bin:$PATH"; fi
command -v java >/dev/null 2>&1 || die "java not found (FuzzTLA needs JDK 25; set JAVA_HOME)"
java_major=$(java -XshowSettings:properties -version 2>&1 | sed -n 's/^ *java\.specification\.version = //p' | cut -d. -f1)
[ "${java_major:-0}" -ge 25 ] || die "FuzzTLA needs JDK 25 or newer (pom.xml maven.compiler.release); found java ${java_major:-unknown}"
MVN=${MVN:-mvn}
command -v "$MVN" >/dev/null 2>&1 || die "$MVN not found (Maven builds target/fuzztla.jar)"

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    elif command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1
    else die "neither sha256sum nor shasum found"; fi
}

mkdir -p "$workdir"
workdir=$(CDPATH= cd -P "$workdir" && pwd)

# 1. ttla ------------------------------------------------------------------------------------
if [ -n "$release" ]; then
    [[ "$release" =~ ^v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]] || die "--release must look like v0.10.0: $release"
    case "$(uname -s)/$(uname -m)" in
        Linux/x86_64) target=x86_64-linux-musl ;;
        Linux/aarch64|Linux/arm64) target=aarch64-linux-musl ;;
        Darwin/arm64) target=aarch64-macos ;;
        Darwin/x86_64) target=x86_64-macos ;;
        *) die "no ttla release asset for $(uname -s)/$(uname -m)" ;;
    esac
    asset="tiger-tla-$target.tar.gz"
    url="https://github.com/voiys/tiger-tla/releases/download/$release"
    rel_dir="$workdir/release-$release"
    rm -rf "$rel_dir"; mkdir -p "$rel_dir"
    log "downloading $url/$asset"
    curl -fsSL -o "$rel_dir/$asset" "$url/$asset"
    curl -fsSL -o "$rel_dir/SHA256SUMS.txt" "$url/SHA256SUMS.txt"
    expected=$(awk -v a="$asset" '$2 == a || $2 == "*" a { print $1 }' "$rel_dir/SHA256SUMS.txt")
    actual=$(sha256 "$rel_dir/$asset")
    [ -n "$expected" ] || die "$asset is not listed in SHA256SUMS.txt of $release"
    [ "$expected" = "$actual" ] || die "checksum mismatch for $asset: expected $expected, got $actual"
    log "sha256 ok: $actual  $asset"
    tar -xzf "$rel_dir/$asset" -C "$rel_dir" "tiger-tla-$target/ttla"
    ttla_bin="$rel_dir/tiger-tla-$target/ttla"
fi
[ -f "$ttla_bin" ] && [ -x "$ttla_bin" ] || die "ttla is missing or not executable: $ttla_bin"
ttla_bin=$(CDPATH= cd -P "$(dirname "$ttla_bin")" && pwd)/$(basename "$ttla_bin")
ttla_version=$("$ttla_bin" -version 2>&1 | head -n 1) || die "$ttla_bin -version failed: $ttla_version"
log "ttla: $ttla_bin ($ttla_version)"

# 2. FuzzTLA ---------------------------------------------------------------------------------
fz="$workdir/model-checker-hardening"
if [ -d "$fz/.git" ]; then
    log "updating $fz"
    git -C "$fz" fetch -q --tags origin
else
    log "cloning $upstream_repo"
    git clone -q "$upstream_repo" "$fz"
fi
[ -z "$(git -C "$fz" status --porcelain --untracked-files=no)" ] \
    || die "$fz has local changes to tracked files; remove the directory or commit them"
git -C "$fz" checkout -q --detach "$upstream_rev"
fz_rev=$(git -C "$fz" rev-parse HEAD)
fz_date=$(git -C "$fz" log -1 --format=%cI)
log "FuzzTLA $fz_rev ($fz_date)"

jar="$fz/target/fuzztla.jar"
if [ "$rebuild" = 1 ] || [ ! -f "$jar" ] || [ ! -f "$fz/target/.ttla-check-rev" ] \
        || [ "$(cat "$fz/target/.ttla-check-rev")" != "$fz_rev" ]; then
    log "building FuzzTLA ($MVN -B -q -DskipTests package)"
    (cd "$fz" && "$MVN" -B -q -DskipTests package)
    printf '%s\n' "$fz_rev" > "$fz/target/.ttla-check-rev"
fi
[ -f "$jar" ] || die "the build did not produce $jar"

# 3. generic/ttla.toml and the staged executable ---------------------------------------------
cp "$toml_src" "$fz/generic/ttla.toml"
staged=$(python3 - "$fz/generic/ttla.toml" <<'EOF'
import os, sys, tomllib
path = sys.argv[1]
table = tomllib.load(open(path, "rb"))["generic"]
for key in ("name", "compatibility", "executable", "arguments"):
    if key not in table:
        sys.exit(f"{path}: [generic] lacks {key}")
if table["compatibility"] != "tlc":
    sys.exit(f"{path}: expected compatibility = \"tlc\", found {table['compatibility']!r}")
print(os.path.normpath(os.path.join(os.path.dirname(path), table["executable"])))
EOF
) || die "invalid $toml_src"
mkdir -p "$(dirname "$staged")"
cp "$ttla_bin" "$staged"
chmod 0755 "$staged"
log "staged $staged"

# 4. Contract probe: exit statuses and TLC's statistics line, with the preset's command line ----
probe="$workdir/probe"
rm -rf "$probe"; mkdir -p "$probe"
stats_re='^[0-9]+ states? generated, [0-9]+ distinct states? found, [0-9]+ states? left on queue\.$'
probe_case() { # name expected_status deadlock_flag(yes|no) init next inv [property]
    local name=$1 want=$2 dl=$3 init=$4 next=$5 inv=$6 prop=${7:-}
    local d="$probe/$name"; mkdir -p "$d"
    {
        printf -- '---- MODULE FuzzInput ----\nEXTENDS Naturals\nVARIABLE x\n'
        printf 'Init == %s\nNext == %s\nSpec == Init /\\ [][Next]_x\nInv == %s\n' "$init" "$next" "$inv"
        [ -n "$prop" ] && printf 'Liveness == %s\n' "$prop"
        printf '====\n'
    } > "$d/FuzzInput.tla"
    { printf 'SPECIFICATION Spec\nINVARIANT Inv\n'; [ -n "$prop" ] && printf 'PROPERTY Liveness\n'; } > "$d/FuzzInput.cfg"
    local args=(-workers 1)
    [ "$dl" = yes ] && args+=(-deadlock)
    local got=0
    (cd "$d" && "$staged" "${args[@]}" -config "$d/FuzzInput.cfg" "$d/FuzzInput.tla" > "$d/out.txt" 2>&1) || got=$?
    local stats; stats=$(grep -E "$stats_re" "$d/out.txt" | tail -n 1 || true)
    if [ "$got" != "$want" ] || [ -z "$stats" ]; then
        printf 'probe %-10s FAILED: exit %s (want %s), statistics line: %s\n' "$name" "$got" "$want" "${stats:-<none>}" >&2
        sed 's/^/    /' "$d/out.txt" >&2
        return 1
    fi
    printf 'probe %-10s exit %-3s %s\n' "$name" "$got" "$stats"
}
log "probing the generic-checker contract"
probe_ok=1
probe_case pass     0  yes 'x = 0' "x' = (x + 1) % 5"            'x < 5'                   || probe_ok=0
probe_case safety   12 yes 'x = 0' "x' = x + 1"                  'x < 3'                   || probe_ok=0
probe_case deadlock 11 no  'x = 0' "x < 2 /\\ x' = x + 1"        'TRUE'                    || probe_ok=0
probe_case liveness 13 yes 'x = 0' "x' = (x + 1) % 3"            'TRUE' '<>(x = 2)'        || probe_ok=0
[ "$probe_ok" = 1 ] || { printf 'run_upstream_check: the contract probe failed; not starting the campaign\n' >&2; exit 1; }

# 5. Corpus ----------------------------------------------------------------------------------
if [ "$memory_limit" = 1 ]; then
    command -v systemd-run >/dev/null 2>&1 \
        && systemd-run --user --scope --quiet --collect -p MemoryMax=64M -p MemorySwapMax=0 true >/dev/null 2>&1 \
        || die "no systemd user manager here, so FuzzTLA cannot bound ttla's memory (ADR 0033 §9); pass --no-memory-limit to run without the limit"
    heap=$generic_heap_mb
else
    heap=0
fi

corpus_name="corpus-ttla-$(date -u +%Y%m%dT%H%M%SZ)"
corpus="$fz/$corpus_name"
log "init $corpus_name"
(cd "$fz" && ./bin/fuzztla init --how=pbt --corpus "$corpus_name" --generic generic/ttla.toml)

python3 - "$corpus/config.toml" "$samples" "$heap" "$timeout_sec" "$seed" <<'EOF'
import re, sys, tomllib
path, samples, heap, timeout, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
text = open(path).read()

def table_span(text, name):
    m = re.search(r"(?m)^\[" + re.escape(name) + r"\]\s*$", text)
    if not m:
        sys.exit(f"{path}: no [{name}] table")
    n = re.search(r"(?m)^\[", text[m.end():])
    return m.end(), m.end() + n.start() if n else len(text)

def set_key(text, table, key, value):
    start, end = table_span(text, table)
    body, count = re.subn(r"(?m)^" + re.escape(key) + r" = .*$", f"{key} = {value}", text[start:end], count=1)
    if count != 1:
        sys.exit(f"{path}: [{table}] has no {key}")
    return text[:start] + body + text[end:]

text = set_key(text, "workflow", "checkers", '["tlc", "generic"]')
text = set_key(text, "workflow", "max_entries", str(samples))
text = set_key(text, "mutator", "generation_size", str(min(samples, 1000)))
text = set_key(text, "workflow.tlc", "timeout_sec", timeout)
text = set_key(text, "workflow.generic", "timeout_sec", timeout)
text = set_key(text, "workflow.generic", "max_heap_mb", heap)
if seed:
    text = set_key(text, "seeds", "generator", seed)
open(path, "w").write(text)
cfg = tomllib.loads(text)
assert cfg["workflow"]["checkers"] == ["tlc", "generic"]
assert cfg["generic"]["name"] == "ttla" and cfg["generic"]["executable"].startswith("tools/")
print(f"config: checkers={cfg['workflow']['checkers']} max_entries={cfg['workflow']['max_entries']} "
      f"generation_size={cfg['mutator']['generation_size']} seed={cfg['seeds']['generator']} "
      f"generic.max_heap_mb={cfg['workflow']['generic']['max_heap_mb']} timeout_sec={timeout}")
EOF

# 6. Run -------------------------------------------------------------------------------------
run_args=(run --corpus "$corpus_name")
[ -n "$max_cpus" ] && run_args+=(--max-cpus "$max_cpus")
log "fuzztla ${run_args[*]}"
started=$(date +%s)
set +e
(cd "$fz" && ./bin/fuzztla "${run_args[@]}") 2>&1 | tee "$corpus/run.log"
run_status=${PIPESTATUS[0]}
set -e
elapsed=$(( $(date +%s) - started ))
[ "$run_status" = 0 ] || die "fuzztla run exited with status $run_status (log: $corpus/run.log)"

log "fuzztla export-db"
(cd "$fz" && ./bin/fuzztla export-db --corpus "$corpus_name" --force)

# 7. Summary ---------------------------------------------------------------------------------
python3 - "$corpus/corpus.sqlite" "$corpus" "$fz_rev" "$fz_date" "$ttla_version" "$elapsed" <<'EOF'
import os, sqlite3, sys
db, corpus, rev, date, version, elapsed = sys.argv[1:7]
con = sqlite3.connect(db)
rows = con.execute("SELECT hash, aggregator, tlc, tlcCode, generic, genericCode FROM verdictPair").fetchall()
pairs = {}
for _, agg, tlc, _, gen, _ in rows:
    pairs[(agg, tlc, gen)] = pairs.get((agg, tlc, gen), 0) + 1
verdicts = {"pass", "counterexample"}
wrong = [r for r in rows if r[2] in verdicts and r[4] in verdicts and r[2] != r[4]]
# A crashed stage is stored as "crashed"; such entries never reach the aggregator, so they are
# counted from the stage table rather than from verdictPair.
compared_fail = [r for r in rows if r[1] == "fail" and r[2] is not None and r[4] is not None]
crashes = lambda stage: con.execute(
    "SELECT e.hash, (SELECT group_concat(o.stage || '=' || o.verdict || ifnull('/' || o.code, ''))"
    " FROM stage o WHERE o.entryId = e.id AND o.stage IN ('tlc', 'generic'))"
    " FROM stage s JOIN entry e ON e.id = s.entryId WHERE s.stage = ? AND s.verdict = 'crashed'",
    (stage,)).fetchall()
gen_crash = crashes("generic")
tlc_crash = crashes("tlc")
dirs = {d: len(os.listdir(os.path.join(corpus, d))) for d in sorted(os.listdir(corpus))
        if d[:2].isdigit() and os.path.isdir(os.path.join(corpus, d))}
print()
print(f"FuzzTLA         {rev} ({date})")
print(f"ttla            {version}")
print(f"corpus          {corpus}")
print(f"run time        {elapsed} s")
print(f"entries         {len(rows)} with an aggregator verdict; "
      f"aggregator pass {sum(r[1] == 'pass' for r in rows)}, fail {sum(r[1] == 'fail' for r in rows)}")
print("verdict pairs   (aggregator, tlc, ttla): count")
for key in sorted(pairs, key=lambda k: (-pairs[k], str(k))):
    print(f"                {key}: {pairs[key]}")
print(f"quarantined     {dirs.get('00-known-defects', 0)} candidates matched a known-defect signature")
print(f"crashes         tlc {len(tlc_crash)}, ttla {len(gen_crash)}")
# The aggregator matches failures by verdict, so a parse failure (150/151) of one checker against
# an evaluation failure (75) of the other agrees. Report those; they do not fail the check.
codes = [r for r in rows if r[1] == "pass" and r[2] == "fail" and r[4] == "fail" and r[3] != r[5]]
print(f"code mismatches {len(codes)} (both fail, different failure codes; informational)")
for r in codes:
    print(f"  {r[0]}  tlc=fail/{r[3]} ttla=fail/{r[5]}")
print(f"wrong verdicts  {len(wrong)} (pass against counterexample)")
print(f"disagreements   {len(compared_fail)} (aggregator fail with no crash on either side)")
for r in wrong + [r for r in compared_fail if r not in wrong]:
    print(f"  {r[0]}  aggregator={r[1]} tlc={r[2]}/{r[3]} ttla={r[4]}/{r[5]}")
for h, stages in gen_crash:
    print(f"  ttla crash {h}  {stages}")
for h, stages in tlc_crash:
    print(f"  tlc crash  {h}  {stages}")
print("entries live under " + corpus + "/03aggregator-fail; render one with"
      " ./bin/fuzztla print --corpus <corpus> --spec <entry>.cbor")
sys.exit(1 if wrong or compared_fail or gen_crash else 0)
EOF
