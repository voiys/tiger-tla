#!/bin/sh
# Run an installed TigerStyle linter or unified pure-Zig runner against the repo.
#
#   tools/lint/run.sh lint [tiger-lint args...]     unified pure-Zig runner (precommit/sweep/self-test)
#   tools/lint/run.sh precommit [zlinter args...]   fast zlinter gate, ~0.3s
#   tools/lint/run.sh sweep [zlinter args...]       zlinter gate plus legacy backlog
#   tools/lint/run.sh ast-clones [args...]          native Zig AST Type-3 clone detector
#
# The binaries are rebuilt automatically when any rule, runner, or build file is newer.
set -eu

mode=${1:?usage: run.sh <lint|precommit|sweep|ast-clones> [args...]}
shift
case "$mode" in
lint | precommit | sweep | ast-clones) ;;
*)
    echo "run.sh: unknown mode '$mode' (lint, precommit, sweep, or ast-clones)" >&2
    exit 2
    ;;
esac

here=$(cd "$(dirname "$0")" && pwd)
case "$mode" in
lint) bin="$here/zig-out/bin/tiger-lint" ;;
ast-clones) bin="$here/zig-out/bin/ast-clones" ;;
*) bin="$here/zig-out/bin/zlinter-$mode" ;;
esac
zig_cmd=$(command -v zig) || {
    echo "run.sh: zig not found on PATH" >&2
    exit 2
}

# Resolve the concrete binary + lib_dir inside the repo so version-manager shims
# (e.g. mise) do not drift to a different Zig version when ZLINTER_CWD is a temp dir.
zig_env=$(cd "$here" && "$zig_cmd" env)
zig_exe=$(printf '%s\n' "$zig_env" | sed -n 's/.*\.zig_exe = "\(.*\)",.*/\1/p')
lib_dir=$(printf '%s\n' "$zig_env" | sed -n 's/.*\.lib_dir = "\(.*\)",.*/\1/p')
if [ -z "$zig_exe" ] || [ -z "$lib_dir" ]; then
    echo "run.sh: cannot read zig_exe/lib_dir from '$zig_cmd env'" >&2
    exit 2
fi

stale=$(find "$here/rules" "$here/runner" "$here/ast_clones.zig" "$here/build.zig" "$here/build.zig.zon" -newer "$bin" 2>/dev/null | head -n 1)
if [ ! -x "$bin" ] || [ -n "$stale" ]; then
    (cd "$here" && "$zig_exe" build install >&2)
fi

if [ "$mode" = "lint" ] || [ "$mode" = "ast-clones" ]; then
    cd "$here/../.."
    exec "$bin" "$@"
fi
cd "${ZLINTER_CWD:-$here/../..}"
case " $* " in
*" --include "*) ;;
*) set -- --include src tools build.zig --exclude tools/lint "$@" ;;
esac
exec "$bin" --zig_exe "$zig_exe" --zig_lib_directory "$lib_dir" "$@"
