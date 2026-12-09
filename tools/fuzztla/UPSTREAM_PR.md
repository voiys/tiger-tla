# Upstream PR: `generic/ttla.toml` for FuzzTLA (tlaplus/model-checker-hardening)

Status: **draft, not submitted.** Nothing has been pushed, forked or opened upstream.

Recommendation: fix findings F1, F2, F4 and F5 (verdict-affecting), F6 (failure code) and F3 (a
dangling slice) in
ttla, cut a patch release, set `TTLA_VERSION` and `executable` to it, rerun
`tools/fuzztla/run_upstream_check.sh --release vX.Y.Z --samples 1000`, then open the PR. The
adapter and the Makefile target themselves are ready; they need only the version bump.

## 1. What was audited

| item | value |
| --- | --- |
| upstream repository | https://github.com/tlaplus/model-checker-hardening |
| upstream `main` HEAD | `fba710857834a9edade03bfcbb5a37ab117d78fe` (2026-12-06T18:25:13+01:00, "Add blog post link to README") |
| last generic-checker change | `278b7f7` "Add tlx generic checker preset and pinned build" (PR #461, 2026-12-05) |
| FuzzTLA build | `mvn -B -q -DskipTests package`, Temurin 25.0.5.1+2, Maven 3.9.11 |
| TLC in `target/tla2tools.jar` | `ee917f66ce5cd75fe18845f5fdd9aa0dbdf41e9c` (Implementation-Version 2.0 2026-12-06) |
| Apalache | 0.63.0 per `pom.xml`; not run (`checkers = ["tlc", "generic"]`) |
| ttla | v0.10.0, tag commit `f801f9939a402458b6747d65cff69198f379a8df`, `tiger-tla-x86_64-linux-musl.tar.gz` sha256 `a214399d8a6f5aeddfb704965ba894cf7890e0572901e29d33499c9345d43627` (matches the release's `SHA256SUMS.txt`), extracted `ttla` sha256 `790b8c2f601f70ba3ffab71acebb2e588f153d3587170d38a7f7f762a70fd6a7` |
| host | Boat `small` sandbox: 2 vCPU, 4 GB, Ubuntu 24.04, kernel 6.8, systemd user manager present |

Read in full: `docs/decisions/0033-generic-checker.md` (with the revisions of 2026-12-01, -03, -03,
-04), `docs/manual/generic-checker.md`, every `generic/*.toml` (`everystate`, `manyan`,
`manyan-symbolic`, `tla-rs`, `tlx`, `warpspec`, `warpspec-gpu`), the `Makefile` checker targets,
`AGENTS.md`, and the source of `GenericCheckerBackend`, `GenericConvention`,
`TlcOutcomeClassifier`, `TlcCommandLineMetrics`, `TlcConfiguration`, `OneShotTool`,
`BoundedOutputCapture`, `MemoryScope` usage, and `findings/TLC/tlc-002.md`.

## 2. Contract audit: what FuzzTLA expects and what ttla v0.10.0 does

| contract (upstream source) | ttla v0.10.0 | status |
| --- | --- | --- |
| `[generic]` needs exactly `name`, `compatibility`, `executable`, `arguments`; `executable` is relative to the TOML file; `init --generic` copies it into `tools/` (ADR 0033 §1, §4) | `fuzztla init --generic generic/ttla.toml` copied `../target/checkers/ttla-0.10.0` to `tools/ttla-0.10.0` and wrote the table | ok |
| argv `-workers 1 -deadlock -config {config} {module}` with absolute paths, cwd = the invocation directory (`GenericInvocation`, `OneShotTool.attempt`) | accepted; same argv as `everystate.toml` and `manyan.toml` | ok |
| `Apalache.tla` and `Variants.tla` written into `{dir}`, module `EXTENDS` them (ADR 0033 §4, probe P1) | resolved from the module's directory; `ApaFoldSet` module checks and matches TLC's counts | ok, so `apalache` stays `true` |
| exit statuses classified by `TlcOutcomeClassifier.classifyCommandLine`: 0 pass; 10–14 counterexample; 75–77 `spec_eval`; 150/151 `parse`; 255 with `TLC can't handle a number this big.` → `spec_eval`; anything else crash | 0, 10, 11, 12, 13, 14, 75, 150, 151 all match TLC's CLI on probe modules (table in §4.1) | ok |
| statistics line `^(\d+) states? generated, (\d+) distinct states? found, (\d+) states? left on queue\.$` (MULTILINE, last match, queue 0, pass only) (`TlcCommandLineMetrics`) | byte-identical to TLC on every probe, including 29041/14641 with no digit grouping | ok |
| stdout and stderr merged, first 1 MiB kept (`OneShotTool`, `BoundedOutputCapture`) | the statistics line is printed last; outputs are small | ok |
| `MemoryScope`: `systemd-run --user --scope ... MemoryMax=<max_heap_mb>M` around the tool; 137 is a crash (ADR 0033 §9) | ran under the scope in both campaigns (512 MB and 1024 MB); no 137 | ok |
| fairness, temporal properties (`fairness`, `properties` default `true`) | WF/SF and `PROPERTY` checked; liveness exits 13 like TLC | ok, defaults kept |
| `errors = "exact"` (default) | ttla uses TLC's statuses | ok, default kept |

Differences that do not change a verdict (documented, no action needed for the PR):

- **Evaluation errors raised inside standard-module operators exit 75 in ttla, 255 in TLC.**
  `Next == x' = x + 1` from `x = 2147483647` (`Overflow when computing 2147483647+1`, TLC
  `EC.TLC_MODULE_OVERFLOW` 2178 → 255) and `Next == x' = Head(<<>>)` (2184 → 255). This is TLC's
  open finding `tlc-002`; FuzzTLA records TLC's side as a crash and compares nothing. ttla's 75
  is the status `tlc-002` asks TLC for.
- **An out-of-range literal that is evaluated** (`Init == x = 3000000000`): ttla prints TLC's
  `TLC can't handle a number this big.` and exits 75; TLC exits 255. Both classify as `spec_eval`.

## 3. Findings: ttla v0.10.0 against TLC `ee917f6` (FuzzTLA `fba7108`)

Reproduce each with the module below, the configuration `SPECIFICATION Spec` / `INVARIANT Inv`,
and `ttla -workers 1 -deadlock -config FuzzInput.cfg FuzzInput.tla` against
`java -cp tla2tools.jar tlc2.TLC -workers 1 -deadlock -config FuzzInput.cfg FuzzInput.tla`.
Common header and footer:

```tla
---- MODULE FuzzInput ----
EXTENDS Integers, Apalache
VARIABLE x
Init == x = 0
Next == x' = x
Spec == Init /\ [][Next]_x
\* Inv == ... (per finding)
====
```

### F1. An operator applied to a state-level argument it ignores is treated as constant-level (verdict: counterexample → parse)

```tla
Op(p) == FALSE
Inv == Op(x)
```

ttla exits **151**, `Error: The invariant of Inv is equal to FALSE`. TLC exits **12**,
`Invariant Inv is violated by the initial state`. ttla's constant-`FALSE` check (the SpecProcessor
parity from Wave 25) treats `Op(x)` as level 0 because `p` does not occur in the body. TLC
evaluates it per state. The same check fires on properties: corpus entry `ef5d702e` reports
`The property of Prop is equal to FALSE` (151) where TLC evaluates `Prop` and fails with 75.
Corpus entries `11c6571e` (counterexample vs parse) and `ef5d702e`.

### F2. `CASE` as an unparenthesized function-constructor domain does not parse (verdict: counterexample → parse)

```tla
Inv == [a \in CASE TRUE -> {1, 2} |-> a][1] = 1
```

ttla exits **150**, `Could not load module FuzzInput at line 7, column 35: ExpectedBracketForm.`
TLC exits **0**. With `OTHER` the same (column 51). `[a \in (CASE TRUE -> {1, 2}) |-> a]` and
`[a \in IF TRUE THEN {1, 2} ELSE {1} |-> a]` parse in ttla, so the `CASE` arm's expression
consumes or mis-ends at `|->`. Corpus entry `dbc98840` (A, counterexample vs parse), and five entries of B where both fail
but with different codes (`2940096d`, `2f2e6a27`, `6f4ede30`, `d4844247`, `d68713b5`, TLC 75 vs
ttla 150); every one has `\in CASE` before `|->`.

### F3. Parse diagnostics print freed memory as the module name

Any parse error in a module with 39 or more definitions prints the module name as `0xAA` bytes,
Zig's poison pattern for freed or undefined memory:

```text
$ ttla ... FuzzInput.tla | od -An -tx1
43 6f 75 6c 64 20 6e 6f 74 20 6c 6f 61 64 20 6d   Could not load m
6f 64 75 6c 65 20 aa aa aa aa aa aa aa aa aa 20   odule .........
```

Repro: the module above with `D1 == 1` … `D39 == 39` before `Init`, and either F2's `Inv` or
`Inv == [a \in {1} |-> ]`. With 38 definitions the name prints correctly. Deterministic on the
release binary. On the larger corpus inputs the name is not always `0xAA`: entries `d4844247` and
`d68713b5` print other bytes, including NUL, so the freed memory has been reused. The exit status
(150) is still right, so no verdict changes, but the name slice outlives its buffer, probably a
slice into a list that reallocates past a capacity boundary.

### F4. An out-of-range integer literal in an unevaluated branch is not rejected (verdict: spec_eval → pass)

```tla
Inv == IF FALSE THEN 2147483648 > 0 ELSE TRUE
```

ttla exits **0**. TLC exits **255**, `TLC can't handle a number this big.`, which FuzzTLA
classifies as `spec_eval`. TLC rejects literals outside `-2147483648..2147483647` when it
processes the module, wherever they occur (also `-2147483648`, since the literal is
`2147483648` under unary minus, and inside `CASE FALSE -> ...`). ttla rejects them only when it
evaluates them. Corpus entry `5b2d5e89` (literal at line 1393 inside a `CASE` arm).

### F5. `ApaFoldSet` and `ApaFoldSeqLeft` evaluate the initial value eagerly (verdict: pass → spec_eval)

```tla
L(a, b) == TRUE
Inv == ApaFoldSeqLeft(L, CHOOSE y \in {1}: FALSE, <<1>>)
```

ttla exits **75**, `CHOOSE x \in S: P, but no element of S satisfied P.` TLC exits **0**:
`Apalache.tla` defines `ApaFoldSeqLeft` recursively, and TLC passes operator arguments lazily,
so `L` never forces `__v`. Same for `ApaFoldSet(L, CHOOSE y \in {1}: FALSE, {1})` and for
`1 \div 0` as the initial value. With an empty sequence both checkers evaluate `__v` and exit 75.
A plain operator, `F(a) == TRUE` with `Inv == F(CHOOSE y \in {1}: FALSE)`, is already lazy in
ttla. Corpus entry `e0983578`.

### F6. Integer literals of 2^63 or more are a parse error (failure code: spec_eval → parse)

```tla
Inv == x < 9223372036854775808
```

ttla exits **150**, `Could not load module FuzzInput at line 8, column 1: IntegerOverflow.`
(for `850884247036052841491`, the message has no position). TLC exits **255**,
`TLC can't handle a number this big.`, which FuzzTLA classifies as `spec_eval`. Literals from
2^31 to 2^63 − 1 go through ttla's evaluator and print TLC's message with exit 75, so they agree.
Both are failures, so the aggregator agrees, but the failure code differs. Corpus entry
`fbf2df2e` (B).

**Suggested fix for F4 and F6 together:** reject every literal outside
`-2147483648..2147483647` (as written, before unary minus) while processing the module, print
`TLC can't handle a number this big.` and exit 255, as TLC's command line does.
`TlcOutcomeClassifier.classifyCommandLine` maps exactly that status and message to `spec_eval`.

## 4. Verification evidence

### 4.1 Contract probe (exact generic argv, TLC `ee917f6` CLI on the same files)

| case | ttla | TLC | statistics line (both) |
| --- | ---: | ---: | --- |
| pass | 0 | 0 | `6 states generated, 5 distinct states found, 0 states left on queue.` |
| invariant violated | 12 | 12 | `4 states generated, 4 distinct states found, 0 states left on queue.` |
| deadlock, with `-deadlock` | 0 | 0 | `3 states generated, 3 distinct states found, 0 states left on queue.` |
| deadlock, without `-deadlock` | 11 | 11 | – |
| liveness `<>(x = 2)` violated | 13 | 13 | `4 states generated, 3 distinct states found, 0 states left on queue.` |
| liveness with `WF_x(Next)` holds | 0 | 0 | `4 states generated, 3 distinct states found, 0 states left on queue.` |
| `ASSUME 1 = 2` | 10 | 10 | – |
| `Assert(x < 2, "boom")` | 14 | 14 | `3 states generated, 3 distinct states found, 0 states left on queue.` |
| `<<1>>[x + 2]` in `Next` | 75 | 75 | `1 states generated, 1 distinct states found, 0 states left on queue.` |
| `x + "a"` in `Inv` | 75 | 75 | `1 states generated, 1 distinct states found, 1 states left on queue.` |
| syntax error | 150 | 150 | – |
| `INVARIANT NoSuchOp` | 151 | 151 | – |
| `ApaFoldSet` with `EXTENDS Apalache, Variants` | 0 | 0 | `3 states generated, 2 distinct states found, 0 states left on queue.` |
| two counters to 120 | 0 | 0 | `29041 states generated, 14641 distinct states found, 0 states left on queue.` |
| `2147483647 + 1` in `Init` | 75 | 75 | `0 states generated, 0 distinct states found, 0 states left on queue.` |
| `2147483647 + 1` in `Next` | 75 | 255 | tlc-002, TLC side is a crash |
| `Head(<<>>)` in `Next` | 75 | 255 | tlc-002, TLC side is a crash |
| literal `3000000000` in `Init` | 75 | 255 | both `spec_eval` (message match) |

### 4.2 FuzzTLA campaigns (`checkers = ["tlc", "generic"]`, pbt, 2 CPUs, known-defects.toml)

| | campaign A | campaign B |
| --- | --- | --- |
| how | manual `init` + `run` | `run_upstream_check.sh --release v0.10.0 --samples 300 --seed 2912202629 --max-cpus 2` |
| generator seed | 5842730101877706856 | 2912202629 |
| entries admitted / with an aggregator verdict | 100 / 98 | 300 / 293 |
| quarantined by `known-defects.toml` | 16 | 62 |
| aggregator agree / differ | 94 / 4 | 291 / 2 |
| TLC verdicts (pass / cex / fail / crash) | 10 / 15 / 73 / 2 | 19 / 36 / 238 / 7 |
| ttla verdicts (pass / cex / fail / crash) | 10 / 14 / 76 / 0 | 20 / 35 / 245 / 0 |
| wrong verdicts (pass against counterexample) | **0** | **0** |
| both fail, different failure code (aggregator agrees) | 1 (F1) | 7 (5 × F2, 1 × F1, 1 × F6) |
| summed worker time, ttla / TLC | 8 s / 1 m 28 s | 12 s / 2 m 33 s |
| wall time of `fuzztla run` | 64 s | 97 s |
| `generic` `max_heap_mb` (systemd scope) | 512 | 1024 |

All six disagreements reduce to findings in §3:

| entry | TLC | ttla | cause |
| --- | --- | --- | --- |
| `11c6571e` (A) | counterexample | fail 151 | F1 |
| `dbc98840` (A) | counterexample | fail 150 | F2 (and F3 in its message) |
| `5b2d5e89` (A) | fail 255 `number this big` | pass | F4 |
| `e0983578` (A) | pass | fail 75 | F5 |
| `405e2df1` (B) | fail 255 `number this big` | pass | F4 (`-2147483648` in a `CASE` arm) |
| `d6e7ecad` (B) | counterexample | fail 75 | F5 (`ApaFoldSeqLeft` whose operator ignores the accumulator) |

The 9 TLC crashes are TLC-side (`TLC threw an unexpected exception`, `RuntimeException`, error
code 1000 → 255); FuzzTLA compares no verdict for them. ttla did not crash on any input.

## 5. Unified diff against `fba7108`

Adds `generic/ttla.toml`, a `ttla-build` Makefile target that downloads and checksums the release
binary (the pattern of `tlc-build` and `apalache-release`), and the two table rows in
`docs/manual/generic-checker.md`. Tested: `make ttla-build` staged a binary byte-identical to the
verified release; `make ttla-build TTLA_VERSION=0.0.0-nope` fails with curl's 404 and exit 2;
`init --generic generic/ttla.toml` and `run` work from it. Not run: `make user-manual`
(`mkdocs build --strict`); the doc change is two table rows and one sentence.

A source build (`zig build -Doptimize=ReleaseSafe` at a pinned commit, like the Rust checkers)
would need Zig 0.16.0 (`build.zig.zon` `minimum_zig_version`), which the other targets do not
require; the release target needs only curl and tar. Either is easy to switch if maintainers
prefer source builds.

```diff
diff --git a/Makefile b/Makefile
index 755c264..8493ca0 100644
--- a/Makefile
+++ b/Makefile
@@ -13,6 +13,7 @@ WARPSPEC_REPO ?= https://github.com/praveenperera/warpspec
 WARPSPEC_REV ?= 6ba9097e5be6f13ccf717d711c2acc7022a17bef
 EVERYSTATE_REPO ?= https://github.com/mattzcarey/everystate
 TLX_REPO ?= https://github.com/tlaplus-x/tlx
+TTLA_REPO ?= https://github.com/voiys/tiger-tla
 # Earlier checker JARs for `fuzztla init --tool` (ADR 0032); `make clean` removes them.
 CHECKERS_DIR ?= target/checkers
 # A release tag of the tlc-build workflow, tlc-YYYYMMDD-<sha12>.
@@ -27,9 +28,11 @@ TLA_RS_REV ?= 9438572f8278df75427460597ca48b0e0026684c
 EVERYSTATE_REV ?= d29a5f40b0c0f05a664d0fda877342ef8fb05564
 # The tlx revision that tlx-build builds (ADR 0033): a commit or a tag. v0.2.1 development.
 TLX_REV ?= 1140ecb59284e7bcf90ef01e6cfbb383d6aa0450
+# The ttla release that ttla-build downloads (ADR 0033): a release version. 0.10.0 is f801f993.
+TTLA_VERSION ?= 0.10.0
 
 .PHONY: compile test package verify run clean proofs community-modules tlc-build apalache-release \
-	manyan-build tla-rs-build everystate-build tlx-build warpspec-build architecture user-manual
+	manyan-build tla-rs-build everystate-build tlx-build ttla-build warpspec-build architecture user-manual
 
 compile:
 	$(MVN) compile
@@ -165,6 +168,35 @@ everystate-build:
 tlx-build:
 	$(call build-rust-checker,tlx,$(TLX_REPO),$(TLX_REV),tlx)
 
+# Downloads the ttla release TTLA_VERSION for this platform and stages its executable as
+# $(CHECKERS_DIR)/ttla-$(TTLA_VERSION), for the generic checker (ADR 0033). Verifies the archive
+# against the release's SHA256SUMS.txt and keeps it beside the executable. ttla is written in Zig;
+# the release binary needs no toolchain. Needs curl and tar.
+ttla-build:
+	@set -eu; \
+	case "$$(uname -s)/$$(uname -m)" in \
+	Linux/x86_64) target=x86_64-linux-musl ;; \
+	Linux/aarch64|Linux/arm64) target=aarch64-linux-musl ;; \
+	Darwin/arm64) target=aarch64-macos ;; \
+	Darwin/x86_64) target=x86_64-macos ;; \
+	*) echo "no ttla release for $$(uname -s)/$$(uname -m)" >&2; exit 1 ;; \
+	esac; \
+	name=tiger-tla-$$target.tar.gz; \
+	url=$(TTLA_REPO)/releases/download/v$(TTLA_VERSION); \
+	archive=$(CHECKERS_DIR)/ttla-$(TTLA_VERSION)-$$name; \
+	binary=$(CHECKERS_DIR)/ttla-$(TTLA_VERSION); \
+	mkdir -p $(CHECKERS_DIR); \
+	curl -fsSL -o $$archive.part $$url/$$name; \
+	expected=$$(curl -fsSL $$url/SHA256SUMS.txt | awk -v a=$$name '$$2 == a { print $$1 }'); \
+	actual=$$( (sha256sum $$archive.part 2>/dev/null || shasum -a 256 $$archive.part) | cut -d ' ' -f 1); \
+	test -n "$$expected" && test "$$expected" = "$$actual" \
+		|| { echo "checksum mismatch for $$name: expected $$expected, got $$actual" >&2; exit 1; }; \
+	mv $$archive.part $$archive; \
+	tar -xzOf $$archive tiger-tla-$$target/ttla > $$binary.part; \
+	chmod 755 $$binary.part; \
+	mv $$binary.part $$binary; \
+	echo "ttla $(TTLA_VERSION) in $$binary"
+
 # Builds both WarpSpec executables as a portable bundle for the generic checker.
 warpspec-build:
 	@set -eu; \
diff --git a/docs/manual/generic-checker.md b/docs/manual/generic-checker.md
index f95415d..e1f89ee 100644
--- a/docs/manual/generic-checker.md
+++ b/docs/manual/generic-checker.md
@@ -11,7 +11,7 @@ by the `[generic]` table of `config.toml`.
 
 ## 1. Building a checker
 
-The repository builds five checkers at pinned revisions:
+The repository builds five checkers at pinned revisions and downloads one at a pinned release:
 
 | checker | target | revision variable | needs |
 | --- | --- | --- | --- |
@@ -20,10 +20,12 @@ The repository builds five checkers at pinned revisions:
 | [WarpSpec](https://github.com/praveenperera/warpspec), in Rust | `make warpspec-build` | `WARPSPEC_REV` | cargo and a C compiler |
 | [everystate](https://github.com/mattzcarey/everystate), in Rust | `make everystate-build` | `EVERYSTATE_REV` | cargo |
 | [tlx](https://github.com/tlaplus-x/tlx), in Rust | `make tlx-build` | `TLX_REV` | cargo and a C compiler |
+| [ttla](https://github.com/voiys/tiger-tla), in Zig | `make ttla-build` | `TTLA_VERSION` | curl; downloads the release binary |
 
 Each checker is staged under `target/checkers/<checker>-<rev12>`: a binary for
-Manyan, tla-rs, everystate and tlx, or a bundle directory for WarpSpec. To build another
-revision, pass the variable, as in `make manyan-build MANYAN_REV=<sha-or-tag>`.
+Manyan, tla-rs, everystate and tlx, or a bundle directory for WarpSpec. ttla is staged as
+`target/checkers/ttla-<version>`. To build another revision, pass the variable, as in
+`make manyan-build MANYAN_REV=<sha-or-tag>` or `make ttla-build TTLA_VERSION=<version>`.
 
 ## 2. Initializing a corpus
 
@@ -38,6 +40,7 @@ A file with a `[generic]` table describes the checker. The repository ships thes
 | `generic/warpspec-gpu.toml` | WarpSpec NVIDIA GPU with TLC, state invariants only |
 | `generic/everystate.toml` | everystate with TLC |
 | `generic/tlx.toml` | tlx with TLC, in `-tlc` mode with one worker |
+| `generic/ttla.toml` | ttla with TLC |
 
 Name one at `init`:
 
diff --git a/generic/ttla.toml b/generic/ttla.toml
new file mode 100644
index 0000000..a4886c6
--- /dev/null
+++ b/generic/ttla.toml
@@ -0,0 +1,18 @@
+# ttla (tiger-tla), compared with TLC as the generic checker (ADR 0033). Stage the release
+# binary, then name this file at init:
+#
+#   make ttla-build
+#   ./bin/fuzztla init --how=pbt --corpus corpus-ttla --generic generic/ttla.toml
+#
+# ttla follows TLC's command line, configuration file, exit statuses and statistics line. It
+# checks temporal properties and fairness, and it parses the bundled Apalache.tla and
+# Variants.tla, so the template keeps the defaults of errors, fairness, apalache and properties.
+#
+# init copies the executable into the corpus's tools/. The executable is relative to this file;
+# keep its version in step with TTLA_VERSION in the Makefile.
+
+[generic]
+name = "ttla"
+compatibility = "tlc"
+executable = "../target/checkers/ttla-0.10.0"
+arguments = ["-workers", "1", "-deadlock", "-config", "{config}", "{module}"]
```

## 6. PR title and body

**Title:** `Add ttla generic checker preset and pinned release`

**Body** (the numbers are placeholders: fill them in from the post-fix rerun; the v0.10.0 run
has 6 disagreements, §4.2, and must not be quoted as clean):

```markdown
Adds a preset for [ttla](https://github.com/voiys/tiger-tla) (tiger-tla), a TLC-compatible
explicit-state checker written in Zig, as a generic checker (ADR 0033).

- `generic/ttla.toml`: `compatibility = "tlc"`, the same command line as everystate and Manyan
  (`-workers 1 -deadlock -config {config} {module}`), and the default capabilities. ttla uses
  TLC's exit statuses and prints TLC's statistics line, checks temporal properties and fairness,
  and reads the bundled `Apalache.tla` and `Variants.tla`.
- `make ttla-build`: downloads the release `TTLA_VERSION` for the host (x86_64/aarch64 Linux,
  static musl; x86_64/arm64 macOS), verifies it against the release's `SHA256SUMS.txt`, and
  stages it as `target/checkers/ttla-<version>`. No Zig toolchain is needed.
- `docs/manual/generic-checker.md`: the build and preset rows.

Checked against FuzzTLA fba7108 and TLC ee917f6 on Linux x86_64:

- exit statuses 0, 10–14, 75, 150 and 151 and the statistics line match TLC's command line on
  probe modules; `TlcCommandLineMetrics` reads ttla's counts;
- a pbt corpus with `checkers = ["tlc", "generic"]` and `known-defects.toml`: N entries,
  N agree, 0 differ, no ttla crash; ttla's summed worker time X s against TLC's Y min.

ttla X.Y.Z (commit <sha>).
```

## 7. Rerun

```sh
# from the tiger-tla checkout; needs JDK 25, Maven, python3 >= 3.11, git, curl, tar
tools/fuzztla/run_upstream_check.sh --release v0.10.0 --samples 1000 --max-cpus 8 --workdir /tmp/fz
tools/fuzztla/run_upstream_check.sh --ttla-bin zig-out/bin/ttla --samples 1000 --workdir /tmp/fz
```

It probes the contract first and stops if any probe fails; it exits 1 on any wrong verdict,
aggregator failure or ttla crash, and lists the entry hashes. `--no-memory-limit` is for hosts
without a systemd user manager (containers, CI, macOS).

## 8. Post-Wave-29 rerun (F1–F6 fixed, 500 samples on upstream `68911d65`)

After fixing F1–F6 locally in Wave 29 (verified on all 23 probe modules), `run_upstream_check.sh --samples 500 --max-cpus 8` was run against upstream FuzzTLA `68911d6554b475ea71cc2794d585d4d644588e7c` (2026-12-09) on an 8-vCPU Ubuntu 24.04 Boat VM (OpenJDK 25.0.5.1, systemd memory limit 1024 MB):

- **Result:** 485 entries with an aggregator verdict (**483 agree**, 2 differ; **0 wrong verdicts** pass-vs-counterexample; 76 quarantined by `known-defects.toml`; 15 TLC crashes vs 1 shared crash `400235cb` on both TLC and ttla).
- **Speed:** `ttla` summed worker time **1m 38s** vs Java TLC **16m 37s** (**10.2× faster**).
- **F1–F6 status:** 0 recurrences across 500 fresh generated specs (seed `5619922342830102352`).
- **Remaining 2 micro-disagreements before upstream PR:**
  - `1f66f018` (`tlc=fail/150`, `ttla=counterexample/12`): `Inv == ENABLED FALSE` (action-level operator `ENABLED` inside state-level `INVARIANT`).
  - `a679c13b` (`tlc=counterexample`, `ttla=fail/75`): `VariantGetOrElse` evaluating the unused default branch eagerly.
  - `0d8e7db3` (informational, aggregator agrees): `tlc=fail/75`, `ttla=fail/150`.
