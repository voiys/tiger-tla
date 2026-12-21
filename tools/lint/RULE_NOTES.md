# Static Analysis & TigerStyle Rule Notes

Empirical calibration log from deploying `ast-grep`, `zlinter`, `zwanzig`, and `jscpd` across
~294k LOC of Zig `0.17.1` (+ C11, Python, TypeScript). Keep this updated as rules graduate from
wide-sweep warnings to pre-commit errors and as lessons carry forward into future custom AST
linting.

---

## 1. Two-Speed Architecture (Zero-Dep Core)

Root `build.zig.zon` stays strictly zero-dependency (`.dependencies = .{}`). All linter
dependencies live in `tools/lint/build.zig.zon` (isolated `zlinter`), pinned release binaries
cached in `.zig-cache/tools/` (`zwanzig`), and host CLIs (`ast-grep`, `jscpd`).

| Lane | Pre-commit (`< 1s` staged) | Wide sweep (`~10s` full repo) | Why separated |
|---|---|---|---|
| **`ast-grep` (`0.51.4`)** | Hard `error` structural bans across Zig, C11, Python, TS/JS + `ast-grep test` canaries | `warning`/`info` debt (`assert(a and b)`, `while (true)`, `catch {}`, `@panic`, `debug.print`, Py/TS debt) + guarded auto-codemods | Multi-language, `< 80 ms` staged, zero Zig recompile |
| **`zlinter` (`0.17.x`)** | Compiler-exact Zig `0.17.1` built-ins + 7 custom `tiger_*` AST rules + inline suppression audit | Legacy backlog built-ins (`no_panic`, `require_braces`, `import_ordering`, `no_redundant_comptime`, `require_labeled_continue`, `no_inferred_error_unions`, `require_exhaustive_enum_switch`, `max_positional_args(8)`, `no_deprecated`) | Exact `std.zig.Ast` parser; replaces regex/line-splitting loopholes |
| **`zwanzig` (`v0.18.0`)** | 10-rule fast AST/hygiene set (`~30 ms` staged; drops `unused-decl` on `> 1` partial files) | Adds ZIR/CFG engines (`store-violations-engine`, `slice-bounds-engine`, `unreachable-code-engine`, `empty-catch-engine`) + full-repo cross-file `unused-decl` | Intra-procedural ZIR/CFG dataflow + cross-file dead-decl detection |
| **`jscpd` (`5.4.4`)** | Refactor-safe Type-1 clone ratchet (`-l 10 -k 100 --max-size 10mb`, `~260 ms`) | Prod-only (test-stripped, 1:1 line numbers) Type-1 + Type-2 (`--ignore-identifiers=consistent`, filtered) + consolidation ROI clusters + Zig bloat metrics + informational complexity summary (`--summary-by complexity`) | Token/rolling-hash clone detection across modules |

---

## 2. Empirical Traps & False-Positive Lessons (Do Not Re-Learn)

### `ast-grep` (`tree-sitter-zig`)
- **Bare statement patterns silently match 0 times in Zig:** `tree-sitter-zig`'s root grammar expects
  declarations, so `while (true) $BODY` parses as a `container_field`. Always wrap statement
  patterns in `pattern: { context: "fn f() void { ... }", selector: <node_kind> }` or use
  structural `kind:` / `field:` rules.
- **Top-level `ignores:` in `sgconfig.yml` is ignored:** put `ignores:` inside each rule YAML.
- **Inline `asm` clobber structs:** Zig 0.17 `::: .{ .memory = true }` produces localized `ERROR`
  nodes inside the `asm` expression; recovery is clean immediately after.
- **Type-blind bounds rules have ~90–100% FP:** never ship generic `assert($X >= 0)` (catches
  signed `i32`/`i64`) or `assert($X <= std.math.maxInt($T))` (291/331 hits are valid `usize` ->
  `u32`/`u16` downcast guards). Restrict syntactic unsigned checks to `.len`, `.count()`,
  `@intFromPtr`, `@intFromEnum`; leave same-width type checks to a type-aware analyzer.
- **Auto-fix guard on compound assertions:** `assert($A and $B)` rewrite must ONLY fire on a
  direct statement inside a `{}` block — rewriting unbraced `if (cond) assert(a and b);` would
  silently pull `assert(b)` outside the `if`.
- **No built-in ObjC grammar:** `src/metal_host.m` stays checked by `clang -Wall -Wextra -Werror`.

### `zlinter` (`0.17.x`)
- **Rules that fight TigerStyle or have AST classifier FPs (keep off):**
  - `declaration_naming`: `10,215` hits from `min_len < 3`; even with length checks off, flags
    `const Ops = ir.PackedOps(Word)` as a `snake_case` namespace and fn-pointer vars as `TitleCase`
    type factories.
  - `function_naming`: flags `comptime L: usize` uppercase comptime integer params (only exempts
    `: type`).
  - `require_errdefer_dealloc`: high FP rate on arena-backed `ArrayList`s.
  - `field_naming`: disable `*_min_len` (register names `x0`, `r0` in asm modules), keep
    `struct_field_that_is_fn = .snake_case`.
  - `no_swallow_error`: disable `detect_catch_unreachable` (69 bounded `bufPrint`/`ceilPowerOfTwo`
    hits); keep empty `catch` / empty `else`.
- **Nesting depth MUST flatten `else if` chains:** without treating `.@"if"` directly in a parent's
  `else_expr` as same-level, flat CLI flag dispatch chains report false depth 29.
- **Guarding against inline `// zlinter-disable*` gaming:** `zlinter` has no CLI flag to ignore
  disable comments, so enforce TWO layers: (1) `tiger_disable_guard` requires explicit rule ID +
  `- <rationale>`, and (2) `tiger-lint` (`tools/lint/runner/`) parses `--format json` `suppressedMessages` and fails
  loud if any non-suppressible rule (`tiger_*`, `no_unused`, `no_empty_block`,
  `no_hidden_allocations`, `require_fmt`) was suppressed inline.
- **Loopholes closed vs legacy `style_check.zig`:** `noinline fn` was previously invisible (hid 6
  80–106 line functions in `src/general_ir.zig`), `fn_body_cap = 2048` silently ignored giant
  functions, and `tools/` + `build.zig` were unscanned.
- **Zig `0.17.1` compiler quirk:** avoid `"x" ** N` in custom rule sources (path-length-sensitive
  parse rejection observed on `0.17.1`).
- **Stateless `Allocator.ptr` is `undefined` (LLVM UB trap):** Zig's `std.heap.smp_allocator`,
  `page_allocator`, and `c_allocator` set `.ptr = undefined`. NEVER inspect `alloc.ptr` in an
  assertion (`assert(child.ptr != self)` triggers LLVM `poison` UB in `ReleaseSafe` while passing
  under `SafeAllocator` in Debug). Compare `.vtable` (`assert(child.vtable != &vtable)`) instead.
- **Inline suppression loopholes closed:** `zlinter` honors `zlinter-disable*` inside `///` and
  `//!` doc comments and treats `(` as a catch-all delimiter (`rule_ids == null`). Always inspect
  `zlinter`'s parsed `comment.kind` directly AND audit `ast-grep-ignore` + `zwanzig-disable*`
  (including trailing-comma cheats like `zwanzig-disable: dupe-import, - ok`) across all languages.
- **Staged index vs working tree:** pre-commit hooks MUST lint staged index blobs (materialized via
  `git checkout-index` whenever the working tree differs from the index), otherwise reverting a
  bad staged file in the working tree bypasses pre-commit and unstaged WIP false-fails `jscpd`.
- **Version-manager shim drift under temp `cwd`:** resolve the concrete `.zig_exe` and `.lib_dir`
  from `zig env` inside the repo before `cd`ing to a temp `ZLINTER_CWD`; passing a `mise` shim
  path into `zlinter` causes it to resolve the global default Zig version in `/tmp`!
- **`zig fmt` bonus:** Zig `0.17.1` ships `zig fmt --exclude <dir>` and `zig fmt --complexity`
  natively.

### `zwanzig` (`v0.18.0`, Zig `0.17.1` frontend)
- **Partial multi-file `unused-decl` FP & `--config`/`--skip` trap:** passing `1` file skips `pub`
  decls, passing `> 1` partial staged files turns on cross-file `pub` analysis and false-positives
  on exports used by unstaged files. Also, mixing `--config <file>` with `--skip <rule>` in
  `zwanzig v0.18.0` overrides `enabled_rules` and re-enables all other rules! For `> 1` staged
  files, `tiger-lint` reads `enabled_rules` from `.zwanzig.precommit.json` and passes explicit
  `--do` flags minus `unused-decl`; `zlinter` `no_unused` covers single-file dead code and
  full-repo `sweep` runs cross-file `unused-decl`.
- **Silent `--do` typo trap:** `--do unknown-rule` exits `0` with no error. Always lock rule lists
  in `.zwanzig*.json` and guard with `zig build lint-test` (`tiger-lint --mode self-test`) negative canaries.
- **6 noisy rules to keep disabled (`8,894` FPs on TigerStyle / Zig `0.17.1`):**
  `identifier-style` (expects `camelCase` fns), `unused-parameter` (misses uses in labeled
  `switch` arms / `comptime Word: type` / `inline for`), `optional-unwrap` (flags `ArrayList.pop().?`
  after `assert(len > 0)`), `swallowed-error` (flags `catch null` / `catch continue`),
  `stack-escape-engine` (taints scalar returns from bounded stack worklists), and
  `divide-by-zero-engine` (doesn't model `testing.expect(x > 0)`).
- **Custom `resource_models` configured in `.zwanzig.json`:** `zwanzig v0.18.0` supports and strictly
  validates `resource_models` (`method_name`, `receiver_type`, `kind`, optional `return_type`).
  Models for `ValuePool`, `CompactIdTable`, `SchemaPool`, and `aot_wasm_pool` are registered in
  `.zwanzig.json` (`store-violations-engine` runs in wide sweeps; `0` FPs on the pool modules).
  Note: `open`/`close` only tracks handle-returning initializers (void-returning `init_in_place`
  would emit bogus `close without tracked open`), so pools use `alloc` + `free_owned` / `free`.

### `jscpd` (`5.4.4`) + Native `ast-clones` (Zig AST Type-3)
- **`--max-size 10mb` is mandatory:** default `1mb` silently skips `src/general_ir.zig` (`1.28 MB`).
- **Threshold sweet spots (empirically calibrated on 244.5k prod LOC):**
  - Pre-commit dual ratchet (`~240 ms` parallel): Type-1 exact (`-l 10 -k 100`) **plus** Type-2
    (`-l 10 -k 100 --ignore-identifiers=consistent --ignore-literals`), dropping `@import(...)`
    blocks so renaming variables or tweaking constants can no longer bypass pre-commit.
  - Wide token sweep (`~420 ms`): prod-only `T3-med` (`-l 7 -k 60 --ignore-identifiers=consistent
    --ignore-literals --max-gap-lines 5`, import-block + density + self-overlap filtered), which
    bridges 1–5L mid-function edits into full 25–98L clone pairs, plus `--similarity=0.75` over
    authored non-Zig code (`sdk/`, `tools/`, `include/`, `site/src/`, excluding `*.gen.ts`), plus
    an informational-only top-10 `--summary --summary-by complexity` table (`CX`, `LOC`, `CX/1kL`,
    `DUP%`).
  - Trend and advisory modes: `--mode jscpd-history [--range <RANGE>] [--limit <N>]` wraps
    `jscpd --history=<RANGE> --history-limit <N>` (default `origin/main..HEAD`, limit `10`), and
    `--baseline-from-ref <REF>` on `jscpd-ratchet` prints an advisory `--new-only` summary without
    replacing the refactor-safe ratchet. Every invocation passes `--output <temp_dir>` so `report/`
    is never written into the repo root.
  - Native Zig AST Type-3 (`tools/lint/ast_clones.zig`, `~300 ms`): fills the gap where `jscpd
    --similarity` has no Zig grammar. Sweep invokes it with `--min-sim 0.65 --min-nodes 25
    --min-lines 8 --top 50` (bottom-up post-order subtree multiset Jaccard, default `min_unique=14`)
    skipping `test` blocks and `assert(...)` calls (avoiding TigerStyle assertion-boilerplate FPs)
    to catch reordered statements and near-miss functions across files (`match_rec_set_fold` ↔
    `match_rec_set_extrema`, `to_compact_guard` ↔ `to_compact_guard_val`, `write_alias` /
    `alias_text` / `format_alias`).
- **Refactor-safe pre-commit ratchet:** naive `--fail-on-new-clones` false-fails when a refactor
  shrinks/splits a legacy clone (changing its fingerprint). Pass automatically when net dup lines
  `<=` baseline AND no staged file increased its unique duplicated lines.
- **Rejected `jscpd 5.4.4` flags (empirical measurements — do not re-enable as gates):**
  - `--health` / `--dashboard`: **95.3% FP** on Zig — computes `CX` as whole-file branch count
    (`>= 50` flags 78/96 files even when every function is `<= 70` lines). Keep complexity strictly
    informational (`--summary-by complexity` in `sweep`), and track per-module prod LOC,
    per-function nesting depth `>= 5`, and prod Type-2 clone density instead.
  - `--semantic` / `--similarity` on Zig: **no Zig AST grammar** in `jscpd 5.4.4`; silently skips
    Zig files with zero hits. Keep `--similarity=0.75` scoped to non-Zig dirs and rely on native
    `tools/lint/ast_clones.zig` for Zig AST Type-3 clones.
  - `--ignore-identifiers=blind`: **+35.7% cross-file FP** compared to `consistent`, merging
    structurally unrelated code that happens to share token shapes. Always use
    `--ignore-identifiers=consistent`.
  - `--max-gap-lines 8` on blanked prod copies: produces an **858L bogus gap bridge** across
    blanked `test` blocks (matching unrelated code on either side of a blanked gap). Keep
    `--max-gap-lines 5`.

---

## 3. High-ROI Next Rules & Burn-Down Flywheel

1. **Compound assertions (`2,264` hits in `sweep/`):** safe guarded `ast-grep` rewrite on touched
   files, then promote `zig-assert-compound-and` to pre-commit `error`.
2. **OOM-preserving `catch` enforcement:** extend AST checks to flag `catch {}` on error sets that
   include `OutOfMemory` (real bug class caught in `src/dap.zig`).
3. **Modularity ratchet (`tiger_file_length`):** Hard cap tightened from `2,000` -> **`1,000` lines**
   for all new/unpinned files, with a non-blocking split warning at **`750` lines**, a legacy
   monolith split reminder above **`2,000` lines**, and an automatic stale-pin error when a pinned
   file shrinks to `<= 1,000` lines (`zig build lint-test` also rejects pins for deleted files).
   `zig-assert-false`, `zig-raw-mod-syms`, and `zig-no-pipeline-cycle` are pre-commit `error`
   gates, and `zigmax` (`tools/lint/runner/zigmax.zig`) forbids brand-new non-Zig code outside
   explicit justified boundaries with a shrink-only legacy burn-down table.
4. **Legacy recursion ratchet burn-down (`0` remaining — down from `137` pinned intra-file cycles):**
   all 137 legacy pins in `tiger_no_recursion.zig` are burned down to zero (`tiger_file_length.zig`
   and `tiger_max_nesting.zig` are also at `0` legacy pins). Keep all three ratchet tables empty;
   any new recursion or monolith fails pre-commit immediately.
5. **Legacy monolith & clone burn-down (`~8k–14k` LOC remaining ROI after deleting `aot_c_emit`, `bitpack_bfs`, and `bitpack_infer`):**
   - `jit_a64.zig` <-> `jit_x64.zig` (`~2.5k` Type-2 prod dup lines)
   - `gpu_jit_a64.zig` <-> `gpu_jit_x64.zig` (`~1.7k` Type-2 prod dup lines)
   - `general_ir.zig` & `symbolic.zig` intra-file clones + vertical splits (`~3.9k` combined T2 dup)
   - `general_bfs.zig` intra-file clones + vertical splits (`~1.3k` T2 dup)
   Tighten `tiger_file_length.zig` and `tools/hygiene/jscpd-baseline.json` after every reduction
   wave so LOC and clone count can only move monotonically downward.
   - Wave 4 JIT completed; shared lowering/arch modules (`jit_arch.zig`, `jit_common.zig`,
     `jit_lower_*.zig`, `gpu_jit_arch.zig`, `gpu_jit_common.zig`, `gpu_jit_lower_*.zig`) factored
     out of the arch backends.
6. **Bug-class pre-commit `ast-grep` rules (6 new zero-FP `error` gates):**
   - `zig-no-cwd-create-dir-path`: bans direct `std.Io.Dir.cwd().createDirPath` /
     `Dir.cwd().createDirPath` / `cwd.createDirPath` outside `src/mem_util.zig`,
     `tools/perf_gate/proc.zig`, and `tools/lint/runner/proc.zig` (macOS symlink `NotDir` bug).
   - `zig-no-a64-x18`: bans `.x18` in `src/*jit*.zig` (reserved macOS Apple Silicon register).
   - `zig-no-retired-tiers`: bans referencing/importing removed `bitpack_bfs`, `bitpack_infer`,
     or `aot_c_emit` in `src/**/*.zig` (identifiers and `@import(...)` only, comments ignored).
   - `zig-no-allocator-ptr-inspect`: bans inspecting `(gpa|alloc|allocator|child).ptr` inside
     `assert(...)` (stateless allocators set `.ptr = undefined`, causing ReleaseSafe poison UB).
   - `zig-assert-intfrombool-bound`: bans tautological
     `assert(@intFromBool(...) <= 1 / < 2 / >= 0)`.
   - `zig-no-post-deinit-field-read`: bans asserting `$X.capacity` / `$X.count()` / `$X.items.len`
     `== 0` after `$X.deinit(...)` without re-initializing `$X` to `.empty` / `.{}`.
7. **Custom `oxlint`-style single-pass Zig AST linter (future):** combine `zlinter`'s `std.zig.Ast`
   rules + `ast-grep`'s Zig patterns + `jscpd`'s prod-only metrics into one zero-dep `< 100 ms`
   binary with built-in ratchet files, `else if`-flattened nesting, type-aware assert quality, and
   non-suppressible rule enforcement baked into the runner.
