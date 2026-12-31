//! Stable RFC #15-aligned diagnostic and error code registry (`E1001`-`E5020`),
//! result classifiers for JSON enrichment, and `ttla explain` text/JSON renderers.
const std = @import("std");
const assert = std.debug.assert;
const conform = @import("conform.zig");
const json_doc = @import("json_doc.zig");
const trace = @import("trace.zig");
const types = @import("types.zig");

pub const Category = enum(u8) {
    parse,
    config,
    runtime,
    semantic,
    verdict,
    conform,
    usage,

    pub fn label(self: Category) []const u8 {
        const name = @tagName(self);
        assert(name.len > 0);
        return name;
    }
};

pub const ErrorInfo = struct {
    code: []const u8,
    slug: []const u8,
    category: Category,
    exit_code: u8,
    title: []const u8,
    summary: []const u8,
    cause: []const u8,
    fix: []const u8,
    example_bad: []const u8,
    example_good: []const u8,
    hints: []const []const u8,
};

const fields_per_entry = 6;
const catalog_rows = [_][]const u8{
    // ---- E1xxx: Lexer, syntax, module framing, and PlusCal parse errors ----
    "E1001|syntax-error|parse|150|TLA+ syntax error",
    "The parser encountered an unexpected token or malformed TLA+ construct.",
    "Invalid token order, misaligned /\\ or \\/ bullets, or missing delimiter.",
    "Align /\\ and \\/ junction columns, close delimiters, and check operators.",
    "Init == /\\ x = 0\n       /\\ y = 0\tInit == /\\ x = 0\n        /\\ y = 0",
    "Align every /\\ or \\/ bullet in a junction list at the exact same column.\n" ++
        "Run `ttla fix Spec.tla` to detect common syntax and Unicode issues.",
    "E1002|unterminated-comment|parse|150|Unterminated block comment",
    "A `(* ... *)` block comment reached EOF without a matching `*)`.",
    "Missing closing `*)` or unmatched nested `(*` inside a block comment.",
    "Close every `(*` with a matching `*)` (TLA+ block comments nest).",
    "(* Draft note\nInit == x = 0\t(* Draft note *)\nInit == x = 0",
    "TLA+ block comments nest; ensure every `(*` has a matching `*)`.",
    "E1003|unterminated-string|parse|150|Unterminated string literal",
    "A double-quoted string literal reached end-of-line or EOF without `\"`.",
    "Missing closing quote or unescaped backslash inside a string literal.",
    "Add the closing `\"` on the same line and escape quotes as `\\\"`.",
    "Init == state = \"ready\tInit == state = \"ready\"",
    "TLA+ string literals cannot span raw newlines; close `\"` on the same line.",
    "E1004|unicode-or-unexpected-char|parse|150|Unexpected or Unicode operator character",
    "Source contains a non-ASCII operator or unexpected character outside comments.",
    "Unicode math operators or smart quotes pasted into ASCII TLA+ source.",
    "Run with `--unicode` to normalize in memory, or rewrite via `ttla fix --write`.",
    "Init ≜ x ∈ {0, 1} ∧ x′ = 1\tInit == x \\in {0, 1} /\\ x' = 1",
    "Pass `--unicode` to normalize RFC-5 Unicode TLA+ operators on the fly.\n" ++
        "Run `ttla fix --write Spec.tla` to convert Unicode operators to portable ASCII TLA+.",
    "E1005|missing-module-framing|parse|150|Missing module header or closing `====` footer",
    "Module is missing `---- MODULE Name ----`, `====`, or has ``` fences.",
    "Truncated file, omitted `====` footer, or stray Markdown ``` fences.",
    "Wrap the module in `---- MODULE Name ----` and `====`, and remove ``` fences.",
    "EXTENDS Naturals\nVARIABLE x\nInit == x = 0\t" ++
        "---- MODULE Spec ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\n====",
    "Every TLA+ module must begin with `---- MODULE Name ----` and end with `====`.\n" ++
        "Run `ttla fix --write Spec.tla` to repair missing module framing.",
    "E1006|duplicate-module-header|parse|150|Duplicate `---- MODULE` header",
    "Two `---- MODULE` headers appeared without an intervening `====` footer.",
    "Duplicated module preamble from copy-paste or LLM regeneration.",
    "Remove the duplicate `---- MODULE ... ----` line or close the first module.",
    "---- MODULE Foo ----\n---- MODULE Foo ----\nVARIABLE x\n====\t" ++
        "---- MODULE Foo ----\nVARIABLE x\n====",
    "Run `ttla fix --write Spec.tla` to strip duplicate module headers.",
    "E1007|cross-lang-operator|parse|150|Non-TLA+ operator from another programming language",
    "Expression uses C/Python-style `&&`, `||`, `!=`, `:=`, or `==` equality.",
    "Cross-language syntax leakage in a TLA+ expression outside PlusCal.",
    "Use `/\\` (and), `\\/` (or), `/=` (not equal), and `=` (equality) in TLA+.",
    "Step == x != 0 && y == 1\tStep == x /= 0 /\\ y = 1",
    "In TLA+: `/\\` is AND, `\\/` is OR, `/=` is NOT EQUAL, `=` compares, `==` defines.\n" ++
        "Run `ttla fix Spec.tla` to preview automated repairs.",
    "E1008|pluscal-error|parse|150|PlusCal syntax or translation error",
    "The embedded PlusCal algorithm failed to parse or translate to TLA+.",
    "Invalid PlusCal syntax, missing `end algorithm;`, or missing label after jump.",
    "Fix the PlusCal block and translate with `ttla pcal -stdout Spec.tla`.",
    "(* --algorithm A variable x = 0; begin x := 1; *)\t" ++
        "(* --algorithm A variable x = 0; begin L1: x := 1; end algorithm; *)",
    "Run `ttla pcal -stdout Spec.tla` to check PlusCal translation diagnostics.",
    "E1009|module-not-found|parse|150|Referenced TLA+ module file not found",
    "An `EXTENDS` or `INSTANCE` module could not be located on disk or in stdlib.",
    "Missing module file, filename/module-name mismatch, or missing `-DTLA-Library`.",
    "Ensure `<Name>.tla` exists beside the spec or add `-DTLA-Library=DIR`.",
    "EXTENDS MyHelpers  \\* MyHelpers.tla not in search path\tttla -DTLA-Library=./lib Spec.tla",
    "Pass `-DTLA-Library=dirA:dirB` (or set `TLA_LIBRARY`) for external modules.\n" ++
        "Verify the file stem matches the `MODULE Name` header exactly (case-sensitive).",
    "E1010|source-too-large|parse|150|Source file exceeds maximum size",
    "Input `.tla` or `.cfg` file exceeds the bounded 16 MiB parser limit.",
    "Oversized generated input or binary file passed as a TLA+ spec.",
    "Split large specifications into modules and pass a valid UTF-8 `.tla` file.",
    "ttla huge_dump.bin\tttla Spec.tla",
    "Confirm the input path points to a UTF-8 `.tla` source file.",
    // ---- E2xxx: Configuration (.cfg) errors ----
    "E2001|cfg-missing|config|151|Missing `.cfg` configuration file",
    "No `.cfg` file was found for the spec and no `-config` path was provided.",
    "`<Spec>.cfg` does not exist next to `<Spec>.tla`.",
    "Create `<Spec>.cfg`, pass `-config Other.cfg`, or pass `--auto-cfg`.",
    "ttla Spec.tla  \\* without Spec.cfg\tttla --auto-cfg Spec.tla",
    "Create `<Spec>.cfg` with `SPECIFICATION Spec` or `INIT Init` / `NEXT Next`.\n" ++
        "Pass `--auto-cfg` (or `ttla fix --auto-cfg --write Spec.tla`) to infer a `.cfg`.",
    "E2002|cfg-syntax-error|config|151|Configuration file syntax error",
    "Malformed directive, constant assignment, or token in the `.cfg` file.",
    "Unknown `.cfg` keyword, missing `=` in CONSTANT, or invalid constant value.",
    "Use valid TLC `.cfg` syntax (`SPECIFICATION`, `INIT`, `NEXT`, `CONSTANT`, etc.).",
    "CONST Max 3\tCONSTANT Max = 3",
    "Check `.cfg` keywords: CONSTANT, INIT, NEXT, SPECIFICATION, INVARIANT, PROPERTY.",
    "E2003|cfg-missing-spec|config|151|Configuration missing SPECIFICATION or INIT/NEXT",
    "The `.cfg` specifies neither `SPECIFICATION` nor an `INIT` + `NEXT` pair.",
    "Empty `.cfg` or `INIT` without `NEXT` (or conflicting `SPECIFICATION` + `INIT`).",
    "Declare either `SPECIFICATION Spec` or both `INIT Init` and `NEXT Next`.",
    "INVARIANT TypeOK\tINIT Init\nNEXT Next\nINVARIANT TypeOK",
    "Do not mix `SPECIFICATION` with `INIT`/`NEXT` in the same `.cfg`.",
    "E2004|unassigned-constant|config|151|Unassigned `CONSTANT`",
    "A `CONSTANT` declared in the `.tla` module has no value in the `.cfg` file.",
    "Every declared constant must be assigned a finite value or model-value set.",
    "Add `CONSTANT Name = value` (or `CONSTANT Procs = {p1, p2}`) to `.cfg`.",
    "\\* Spec has CONSTANT N, but Spec.cfg omits N\tCONSTANT N = 3",
    "Keep constant bounds small first (2-3 nodes or integers) to avoid state explosion.",
    "E2005|cfg-undeclared-constant|config|151|Undeclared `CONSTANT` in `.cfg`",
    "The `.cfg` assigns a `CONSTANT` name not declared in the `.tla` module.",
    "Typo in constant name or stale `.cfg` entry after editing the spec.",
    "Declare `CONSTANT Name` in the `.tla` module or fix the name in `.cfg`.",
    "CONSTANT MaxNodes = 3  \\* spec declares CONSTANT Nodes\tCONSTANT Nodes = {n1, n2, n3}",
    "Verify constant names match `CONSTANT`/`CONSTANTS` in the `.tla` header.",
    "E2006|cfg-undefined-ref|config|151|Undefined operator referenced in `.cfg`",
    "An `INIT`, `NEXT`, `SPECIFICATION`, `INVARIANT`, or `PROPERTY` is undefined.",
    "Misspelled operator name in `.cfg` or operator not defined in the root module.",
    "Define the operator in the `.tla` module or correct the reference in `.cfg`.",
    "INVARIANT TypeOk  \\* spec defines TypeOK\tINVARIANT TypeOK",
    "Operator names in TLA+ and `.cfg` files are case-sensitive.",
    "E2007|cfg-invalid-symmetry|config|151|Invalid `SYMMETRY` configuration",
    "The `SYMMETRY` definition does not evaluate to a valid permutation set.",
    "`SYMMETRY` used with non-model-value set or malformed `Permutations(...)`.",
    "Define `Sym == Permutations(Procs)` for model values, or use `--auto-symmetry`.",
    "SYMMETRY Procs\tSYMMETRY Permutations(Procs)  \\* or pass --auto-symmetry",
    "Try `--auto-symmetry` for automatic certified symmetry detection.",
    // ---- E3xxx: Runtime & evaluation errors ----
    "E3001|eval-spec-error|runtime|75|Evaluation error in spec/action/nested expression " ++
        "(TLC EC 2100)",
    "Evaluating `Init`, `Next`, a constraint, or a nested expression failed.",
    "Type error, domain error, unprimed variable, or failed `CHOOSE` during search.",
    "Inspect the nested expression stack in the message and guard preconditions.",
    "Next == x' = Head(q) /\\ Len(q) > 0\tNext == Len(q) > 0 /\\ x' = Head(q)",
    "Place domain/emptiness guards BEFORE indexing or calling `Head`/`Tail`.\n" ++
        "Re-run without `-json` to read the full evaluation message.",
    "E3002|eval-invariant-error|runtime|76|Evaluation error while checking an invariant " ++
        "(TLC EC 2111)",
    "An `INVARIANT` raised an evaluation error instead of returning a boolean.",
    "Invariant returned a non-boolean, accessed missing record key, or bad domain.",
    "Ensure every `INVARIANT` returns BOOLEAN and guards key/index lookups.",
    "Inv == f[k] > 0  \\* k not always in DOMAIN f\tInv == k \\in DOMAIN f => f[k] > 0",
    "Guard record/function lookups with `k \\in DOMAIN f => ...`.",
    "E3003|unprimed-next-var|runtime|75|Next-state variable not assigned",
    "An action produced a successor state without assigning every `VARIABLE`.",
    "A state variable was neither primed (`v' = ...`) nor listed in `UNCHANGED`.",
    "Add `UNCHANGED <<...>>` for every variable not updated by the action.",
    "Inc == x' = x + 1  \\* variable y omitted\tInc == x' = x + 1 /\\ UNCHANGED y",
    "Every action disjunct must prime OR `UNCHANGED` every declared `VARIABLE`.",
    "E3004|domain-error|runtime|75|Function application or sequence index out of domain",
    "Applied a function/sequence to a key not in its `DOMAIN` (or `Head(<<>>)`).",
    "Out-of-bounds sequence index (TLA+ sequences are 1-indexed) or missing key.",
    "Remember TLA+ sequences are 1-indexed (`1..Len(s)`) and guard with `\\in DOMAIN`.",
    "first == seq[0]\tfirst == IF Len(seq) > 0 THEN seq[1] ELSE 0",
    "TLA+ sequences are 1-indexed (`1..Len(s)`), not 0-indexed.",
    "E3005|type-mismatch|runtime|75|Runtime value type mismatch",
    "An operator received a value of an incompatible TLA+ type.",
    "Comparing incompatible values (e.g. Int and String) or non-boolean in `/\\`.",
    "Check `TypeOK` and ensure both operands have compatible types.",
    "Bad == \"a\" + 1\tGood == x \\in Int /\\ x + 1 > 0",
    "Add a `TypeOK` invariant first to catch type bugs on the initial state.",
    "E3006|unbounded-quantifier|runtime|75|Attempted to enumerate an infinite or unbounded set",
    "Model checking tried to enumerate `Nat`, `Int`, `STRING`, or huge set.",
    "Quantifying over `Nat`/`Int` or unbounded state variable without a `CONSTRAINT`.",
    "Bound domains with a finite `CONSTANT` (0..Max), `CONSTRAINT`, or `--symbolic`.",
    "Init == x \\in Nat\tInit == x \\in 0..Max",
    "Replace `Nat`/`Int` with a bounded range `0..Max`, or check with `--symbolic`.",
    "E3007|choose-failed|runtime|75|`CHOOSE` found no matching element",
    "`CHOOSE x \\in S : P(x)` evaluated where no element of `S` satisfied `P`.",
    "Empty domain `S` or predicate `P` false for every element of `S`.",
    "Guard `CHOOSE` with `IF \\E x \\in S : P(x) THEN CHOOSE ... ELSE ...`.",
    "pick == CHOOSE x \\in S : x > 0\t" ++
        "pick == IF \\E x \\in S : x > 0 THEN CHOOSE x \\in S : x > 0 ELSE 0",
    "Always check `\\E x \\in S : P(x)` before `CHOOSE x \\in S : P(x)`.",
    "E3008|division-by-zero|runtime|75|Integer division or modulus by zero",
    "Evaluated `a \\div 0` or `a % 0` (or `%` with non-positive divisor).",
    "Zero divisor in `\\div` or non-positive right operand to `%`.",
    "Guard the divisor with `d > 0` before computing `\\div` or `%`.",
    "q == x \\div y\tq == IF y > 0 THEN x \\div y ELSE 0",
    "In TLA+ `Naturals`/`Integers`, `%` requires a strictly positive right operand.",
    "E3009|eval-limit-exceeded|runtime|255|Evaluation limit or unsupported temporal form",
    "Exceeded `-maxSetSize`, expression depth limit, or unsupported temporal form.",
    "Combinatorial blowup in `SUBSET S` / `[A -> B]` or complex temporal nesting.",
    "Shrink model constants, raise `-maxSetSize`, or rewrite temporal properties.",
    "big == SUBSET (1..30)\tsmall == SUBSET (1..4)",
    "Avoid materializing `SUBSET S` or `[A -> B]` for large sets; check membership.",
    "E3099|runtime-error|runtime|255|General runtime or engine error",
    "An unexpected runtime error or inconclusive `--prove` result occurred.",
    "I/O failure, invalid checkpoint/dump path, or runtime engine exception.",
    "Inspect the `message` field for details and verify file permissions and flags.",
    "ttla -dump /nonexistent/dir/g.dot Spec.tla\tttla -dump /tmp/g.dot Spec.tla",
    "Inspect the `message` field and run `ttla explain 75` for evaluation errors.",
    // ---- E4xxx: RFC #15 / SANY semantic & level-checking errors ----
    "E4200|undefined-symbol|semantic|150|Undefined symbol (SANY name resolution)",
    "An identifier was referenced before declaration or without `EXTENDS`.",
    "Typo, missing `EXTENDS Naturals`/`Sequences`/`FiniteSets`, or forward reference.",
    "Declare the symbol before use (TLA+ requires definition order) or add `EXTENDS`.",
    "Init == Len(s) = 0  \\* without EXTENDS Sequences\tEXTENDS Sequences\nInit == Len(s) = 0",
    "TLA+ resolves names strictly top-to-bottom: define helpers before callers.\n" ++
        "Standard ops need `EXTENDS`: `Naturals`, `Sequences`, `FiniteSets`, `TLC`.",
    "E4201|arity-mismatch|semantic|150|Operator arity mismatch",
    "An operator was called with the wrong number of arguments.",
    "Too few or too many arguments passed to a user or standard library operator.",
    "Match the exact parameter count of the operator declaration.",
    "bad == Len(s, 1)\tgood == Len(s)",
    "Check the operator definition or `sany_symbol` output for expected arity.",
    "E4202|level-error|semantic|150|TLA+ level-checking error",
    "Expression violates TLA+ constant/state/action/temporal level rules.",
    "Primed var in an `INVARIANT`, double prime `x''`, or `f[k]' = v` assignment.",
    "Use `PROPERTY [][Act]_vars` for action checks and `f' = [f EXCEPT ![k] = v]`.",
    "Step == f[k]' = 1\tStep == f' = [f EXCEPT ![k] = 1]",
    "`INVARIANT` takes state predicates (no primes); use `PROPERTY [][A]_v` for steps.\n" ++
        "Never write `f[k]' = v`; write `f' = [f EXCEPT ![k] = v]`.",
    "E4203|missing-unchanged|semantic|150|Action omits `UNCHANGED` for state variable(s)",
    "An action updates some variables without priming or `UNCHANGED`-ing the rest.",
    "One or more `VARIABLES` are neither primed nor in `UNCHANGED` in an action.",
    "Add `UNCHANGED <<...>>` listing every unmodified state variable.",
    "VARIABLES x, y\nStep == x' = x + 1\tVARIABLES x, y\nStep == x' = x + 1 /\\ UNCHANGED y",
    "Every action disjunct in `Next` must constrain the primed value of every variable.",
    "E4204|duplicate-definition|semantic|150|Duplicate symbol definition",
    "The same operator, variable, or constant name is defined more than once.",
    "Two top-level definitions share a name, or a `LET` binding shadows illegally.",
    "Rename one of the conflicting definitions or remove the duplicate declaration.",
    "Init == x = 0\nInit == x = 1\tInit == x = 0",
    "Ensure every top-level `VARIABLE`, `CONSTANT`, and operator name is unique.",
    "E4205|unknown-module|semantic|150|Unknown extended or instanced module",
    "`EXTENDS` or `INSTANCE` names a module not in stdlib or the workspace.",
    "Misspelled standard module name (e.g. `Natural` vs `Naturals`) or missing file.",
    "Use standard names (`Naturals`, `Integers`, `Sequences`, `FiniteSets`, `TLC`).",
    "EXTENDS Natural, Sequence\tEXTENDS Naturals, Sequences",
    "Standard TLA+ modules are plural: `Naturals`, `Integers`, `Sequences`, `FiniteSets`.",
    // ---- E5xxx: Model checking verdicts, conformance, and CLI usage ----
    "E5001|assumption-failed|verdict|10|`ASSUME` failed",
    "A module `ASSUME` or `ASSUMPTION` evaluated to `FALSE` under `.cfg` constants.",
    "Assigned `CONSTANT` values in `.cfg` violate the module's stated assumptions.",
    "Adjust `.cfg` constant assignments so every `ASSUME` evaluates to `TRUE`.",
    "ASSUME N > 0  \\* with CONSTANT N = 0 in .cfg\tCONSTANT N = 2",
    "Check `ASSUME` clauses against your `.cfg` `CONSTANT` assignments.",
    "E5002|deadlock|verdict|11|Deadlock reached",
    "Reached a state from which no `Next` action is enabled.",
    "Genuine protocol deadlock, OR a terminating system checked with deadlock on.",
    "Fix the missing transition/guard, or add `-deadlock` / `CHECK_DEADLOCK FALSE`.",
    "ttla TerminatingSpec.tla  \\* deadlock check on by default\t" ++
        "ttla -deadlock TerminatingSpec.tla",
    "For terminating specs, pass `-deadlock` or add `CHECK_DEADLOCK FALSE` to `.cfg`.\n" ++
        "Re-run with `--diff-trace` to see the exact state where all actions are disabled.",
    "E5003|invariant-violated|verdict|12|Safety invariant violated",
    "A reachable state falsified a `.cfg` `INVARIANT` (or `--prove` found a CTI).",
    "Missing guard, race condition, or overly strong/buggy invariant predicate.",
    "Inspect the counterexample with `--diff-trace` and tighten guards or fix the bug.",
    "Step == x <= Max /\\ x' = x + 1  \\* allows x = Max + 1\tStep == x < Max /\\ x' = x + 1",
    "Re-run without `-json` using `--diff-trace` to inspect the shortest counterexample.\n" ++
        "For `--prove`, check whether the CTI is reachable (real bug) or needs strengthening.",
    "E5004|property-violated|verdict|13|Temporal property (liveness) violated",
    "Found an infinite (lasso) or stuttering behavior violating a `PROPERTY`.",
    "Missing fairness (`WF_vars`/`SF_vars`) in `Spec`, livelock cycle, or starvation.",
    "Add `WF_vars(Act)` / `SF_vars(Act)` to `Spec` or eliminate the livelock cycle.",
    "Spec == Init /\\ [][Next]_vars  \\* no fairness -> stuttering fails <>Done\t" ++
        "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Next)",
    "Without `WF_vars`/`SF_vars`, infinite stuttering violates every `<>P` property.\n" ++
        "Inspect `loop_to` and re-run with `--diff-trace` to inspect the lasso cycle.",
    "E5005|action-property-violated|verdict|13|Action property violated",
    "A reachable transition falsified a `[][A]_v` action property.",
    "Some step changed variables in a way forbidden by the action property.",
    "Inspect the two-state counterexample with `--diff-trace` and fix the action.",
    "Monotonic == [][x' >= x]_x  \\* violated by Reset == x' = 0\t" ++
        "Monotonic == [][x' >= x \\/ x' = 0]_x",
    "Re-run with `--diff-trace` to see the exact pre-state and post-state of the step.",
    "E5006|assertion-failed|verdict|14|`Assert(...)` failed",
    "An explicit `TLC!Assert(cond, msg)` evaluated to `FALSE`.",
    "The asserted condition did not hold during state exploration.",
    "Inspect the assertion message and counterexample trace.",
    "Assert(x >= 0, \"x went negative\")\tGuard x > 0 before decrementing x",
    "Inspect `message` and re-run with `--diff-trace` to see the counterexample.",
    "E5007|tautology|verdict|77|Temporal property is a tautology",
    "A `PROPERTY` simplifies to `TRUE` unconditionally and can never fail.",
    "Vacuous implication or redundant temporal formula in `.cfg` `PROPERTY`.",
    "Verify the temporal property actually constrains the behaviors of interest.",
    "Prop == [](P => P)\tProp == [](Requested => <>Granted)",
    "Check for vacuous implications (`FALSE => ...`) or tautological temporal formulas.",
    "E5010|trace-diverged|conform|20|Execution trace diverges from specification",
    "An observed log state or action has no matching initial state or `Next` step.",
    "Implementation bug, missing spec transition, or unlogged intermediate steps.",
    "Check `diffs`/`diverged_line`; use `--max-hidden-steps N` for unlogged steps.",
    "ttla --trace run.ndjson Spec.tla  \\* diverges at line 4\t" ++
        "ttla --trace run.ndjson --max-hidden-steps 2 Spec.tla",
    "Check `diverged_line` and `diffs` to compare observed vs expected variable values.\n" ++
        "If implementation skips logging internal steps, pass `--max-hidden-steps N`.",
    "E5011|trace-parse-error|conform|21|Trace file unreadable or malformed JSON/NDJSON",
    "Could not open or parse the execution trace input.",
    "Missing trace file, invalid JSON syntax, or non-object trace record.",
    "Provide valid NDJSON (one JSON object per line) or a JSON array of objects.",
    "{x: 1}\t{\"x\": 1}",
    "Each NDJSON line must be a valid JSON object with quoted keys.",
    "E5012|conform-limit|conform|22|Trace conformance candidate state limit exceeded",
    "Too many spec states remained consistent with partial trace observations.",
    "Under-constrained partial observations causing exponential candidate fan-out.",
    "Log more state variables/action names per line or raise `-limit N`.",
    "ttla conform Spec.tla sparse.ndjson\tttla conform -limit 500000 Spec.tla trace.ndjson",
    "Include `\"action\"` labels or more observed variables to narrow candidate states.",
    "E5013|trace-coverage-failed|conform|23|Trace coverage gate failed",
    "Trace matched the spec but failed an explicit coverage or stutter gate.",
    "Uncovered `Next` action, missing observed field, or excess stuttering steps.",
    "Inspect `missing_actions`/`missing_fields`/`stutter_count` and expand test trace.",
    "ttla --trace short.ndjson --require-all-actions Spec.tla\t" ++
        "Exercise every spec action in the trace or adjust coverage flags.",
    "Check `missing_actions` and `missing_fields` in the JSON output.",
    "E5014|quality-gate-failed|verdict|24|Quality, vacuity, mutation, or suite gate failed",
    "A `quality`, `mutate`, `--vacuity`, `--observation`, or `suite` " ++
        "verification gate failed.",
    "Vacuous invariant, dead `Init`/`Next` action, unreachable observation, " ++
        "low mutation score, or suite case mismatch.",
    "Inspect `-json` output to find the failed invariant, dead action, " ++
        "surviving mutant, or mismatched suite case.",
    "ttla quality Spec.tla  \\* vacuous invariant or dead action\t" ++
        "ttla quality --observation Done -json Spec.tla",
    "Run `ttla quality -json Spec.tla` or `ttla mutate -json Spec.tla` for gate details.\n" ++
        "Run `ttla suite -json suite.json` to inspect failing suite cases and expectations.",
    "E5015|observe-ambiguous|conform|22|Log schema is observationally ambiguous for bad traces",
    "One or more buggy execution traces masqueraded as legal under the base log schema.",
    "Logged fields omit state needed to distinguish a faulty execution from legal behavior.",
    "Add one of `minimal_field_sets` from `ttla observe -json` to the log schema.",
    "ttla observe --schema x --bad-trace bad.ndjson Spec.tla\tAdd synthesized minimal fields.",
    "Inspect `masquerading_traces` and `recommended_schemas` in `ttla observe -json`.",
    "E5020|cli-usage-error|usage|1|Command-line usage error",
    "Invalid CLI option, missing argument value, or wrong argument count.",
    "Unknown flag, non-numeric argument, or missing input `.tla` path.",
    "Run `ttla --help` or `ttla skill` to review valid flags and subcommands.",
    "ttla -workers 0 Spec.tla\tttla -workers auto Spec.tla",
    "Run `ttla --help` for CLI flags or `ttla skill` for the complete agent guide.",
};

const catalog_count = catalog_rows.len / fields_per_entry;
comptime {
    assert(catalog_rows.len % fields_per_entry == 0);
}

const hints_pool: [count_hints()][]const u8 = build_hints_pool();

fn count_hints() usize {
    @setEvalBranchQuota(200_000);
    var total: usize = 0;
    var i: usize = 0;
    while (i < catalog_count) : (i += 1) {
        total += std.mem.count(u8, catalog_rows[i * fields_per_entry + 5], "\n") + 1;
    }
    return total;
}

fn build_hints_pool() [count_hints()][]const u8 {
    @setEvalBranchQuota(200_000);
    var out: [count_hints()][]const u8 = undefined;
    var pos: usize = 0;
    var i: usize = 0;
    while (i < catalog_count) : (i += 1) {
        var it = std.mem.splitScalar(u8, catalog_rows[i * fields_per_entry + 5], '\n');
        while (it.next()) |h| : (pos += 1) out[pos] = h;
    }
    assert(pos == out.len);
    return out;
}

fn build_catalog() [catalog_count]ErrorInfo {
    @setEvalBranchQuota(200_000);
    var out: [catalog_count]ErrorInfo = undefined;
    var hpos: usize = 0;
    var i: usize = 0;
    while (i < catalog_count) : (i += 1) {
        const base = i * fields_per_entry;
        var it = std.mem.splitScalar(u8, catalog_rows[base], '|');
        const code = it.next().?;
        const slug = it.next().?;
        const cat = std.meta.stringToEnum(Category, it.next().?).?;
        const exit_code = std.fmt.parseUnsigned(u8, it.next().?, 10) catch unreachable;
        const title = it.next().?;
        assert(it.next() == null);
        var ex_it = std.mem.splitScalar(u8, catalog_rows[base + 4], '\t');
        const ex_bad = ex_it.next().?;
        const ex_good = ex_it.next().?;
        assert(ex_it.next() == null);
        const hlen = std.mem.count(u8, catalog_rows[base + 5], "\n") + 1;
        out[i] = .{
            .code = code,
            .slug = slug,
            .category = cat,
            .exit_code = exit_code,
            .title = title,
            .summary = catalog_rows[base + 1],
            .cause = catalog_rows[base + 2],
            .fix = catalog_rows[base + 3],
            .example_bad = ex_bad,
            .example_good = ex_good,
            .hints = hints_pool[hpos..][0..hlen],
        };
        hpos += hlen;
    }
    assert(hpos == hints_pool.len);
    return out;
}

pub const catalog: [catalog_count]ErrorInfo = build_catalog();

comptime {
    @setEvalBranchQuota(20_000);
    assert(catalog.len >= 30);
    for (catalog, 0..) |entry, i| {
        assert(entry.code.len == 5);
        assert(entry.code[0] == 'E');
        assert(entry.slug.len > 0);
        assert(entry.hints.len >= 1);
        for (catalog[i + 1 ..]) |other| {
            assert(!std.mem.eql(u8, entry.code, other.code));
            assert(!std.mem.eql(u8, entry.slug, other.slug));
        }
    }
}

/// Returns true when the query explicitly asks about exit code 0 (success).
pub fn is_exit_ok_query(query: []const u8) bool {
    assert(query.len <= 1024);
    const trimmed = std.mem.trim(u8, query, " \t\r\n");
    assert(trimmed.len <= query.len);
    return std.mem.eql(u8, trimmed, "0") or
        std.ascii.eqlIgnoreCase(trimmed, "ok") or
        std.ascii.eqlIgnoreCase(trimmed, "E0000");
}

/// Looks up an error entry by `E####` code (case-insensitive) or kebab-case slug.
pub fn lookup_code(code: []const u8) ?*const ErrorInfo {
    assert(catalog.len > 0);
    assert(code.len <= 1024);
    const trimmed = std.mem.trim(u8, code, " \t\r\n");
    if (trimmed.len == 0) return null;
    for (&catalog) |*entry| {
        if (std.ascii.eqlIgnoreCase(entry.code, trimmed) or
            std.ascii.eqlIgnoreCase(entry.slug, trimmed))
        {
            return entry;
        }
    }
    return null;
}

const ExitCodeRule = struct { exit_code: u8, code: []const u8 };
const exit_code_rules = [_]ExitCodeRule{
    .{ .exit_code = 1, .code = "E5020" },   .{ .exit_code = 10, .code = "E5001" },
    .{ .exit_code = 11, .code = "E5002" },  .{ .exit_code = 12, .code = "E5003" },
    .{ .exit_code = 13, .code = "E5004" },  .{ .exit_code = 14, .code = "E5006" },
    .{ .exit_code = 20, .code = "E5010" },  .{ .exit_code = 21, .code = "E5011" },
    .{ .exit_code = 22, .code = "E5012" },  .{ .exit_code = 23, .code = "E5013" },
    .{ .exit_code = 24, .code = "E5014" },  .{ .exit_code = 75, .code = "E3001" },
    .{ .exit_code = 76, .code = "E3002" },  .{ .exit_code = 77, .code = "E5007" },
    .{ .exit_code = 150, .code = "E1001" }, .{ .exit_code = 151, .code = "E2002" },
    .{ .exit_code = 255, .code = "E3099" },
};

/// Looks up the primary error entry associated with a process exit code.
pub fn lookup_exit_code(exit_code: u8) ?*const ErrorInfo {
    assert(catalog.len > 0);
    if (exit_code == 0) return null;
    for (exit_code_rules) |rule| {
        if (rule.exit_code == exit_code) {
            const found = lookup_code(rule.code);
            assert(found != null);
            return found;
        }
    }
    return null;
}

/// Unified lookup accepting `E####`, slug, or numeric exit code string.
pub fn lookup(query: []const u8) ?*const ErrorInfo {
    assert(catalog.len > 0);
    assert(query.len <= 1024);
    if (lookup_code(query)) |entry| return entry;
    const trimmed = std.mem.trim(u8, query, " \t\r\n");
    const n = std.fmt.parseUnsigned(u8, trimmed, 10) catch return null;
    return lookup_exit_code(n);
}

fn by_code_must(comptime code: []const u8) *const ErrorInfo {
    comptime assert(code.len == 5);
    comptime assert(code[0] == 'E');
    const info = lookup_code(code) orelse unreachable;
    assert(std.mem.eql(u8, info.code, code));
    return info;
}

fn has_icase(haystack: []const u8, needle: []const u8) bool {
    assert(needle.len > 0);
    assert(needle.len <= 128);
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    const limit = haystack.len - needle.len;
    while (i <= limit) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

const MsgRule = struct { needles: []const []const u8, code: []const u8 };
const ExactRule = struct { key: []const u8, code: []const u8 };

const lsp_exact_rules = [_]ExactRule{
    .{ .key = "unterminated-comment", .code = "E1002" },
    .{ .key = "unterminated-string", .code = "E1003" },
    .{ .key = "unexpected-char", .code = "E1004" },
    .{ .key = "pluscal-error", .code = "E1008" },
    .{ .key = "unknown-module", .code = "E4205" },
    .{ .key = "arity-mismatch", .code = "E4201" },
    .{ .key = "missing-unchanged", .code = "E4203" },
    .{ .key = "cfg-syntax-error", .code = "E2002" },
    .{ .key = "cfg-undeclared-constant", .code = "E2005" },
    .{ .key = "cfg-undefined-ref", .code = "E2006" },
    .{ .key = "unassigned-constant", .code = "E2004" },
};

const lsp_msg_rules = [_]MsgRule{
    .{ .needles = &.{"undefined"}, .code = "E4200" },
    .{ .needles = &.{ "level", "prime" }, .code = "E4202" },
    .{ .needles = &.{"duplicate"}, .code = "E4204" },
};

const parse_msg_rules = [_]MsgRule{
    .{ .needles = &.{ "cannot find", "FileNotFound", "not found" }, .code = "E1009" },
    .{ .needles = &.{"arity"}, .code = "E4201" },
    .{ .needles = &.{ "undefined", "unknown identifier", "unknown operator" }, .code = "E4200" },
    .{ .needles = &.{ "level", "primed" }, .code = "E4202" },
    .{ .needles = &.{"duplicate"}, .code = "E4204" },
    .{ .needles = &.{"pluscal"}, .code = "E1008" },
    .{ .needles = &.{"SourceTooLarge"}, .code = "E1010" },
    .{ .needles = &.{"unterminated comment"}, .code = "E1002" },
    .{ .needles = &.{"unterminated string"}, .code = "E1003" },
    .{ .needles = &.{ "unicode", "unexpected char" }, .code = "E1004" },
};

const config_msg_rules = [_]MsgRule{
    .{ .needles = &.{ "no configuration", "cannot open", "FileNotFound" }, .code = "E2001" },
    .{ .needles = &.{ "unassigned", "no value", "missing constant" }, .code = "E2004" },
    .{ .needles = &.{"undeclared"}, .code = "E2005" },
    .{ .needles = &.{ "undefined", "unknown operator", "not defined" }, .code = "E2006" },
    .{ .needles = &.{"symmetry"}, .code = "E2007" },
    .{ .needles = &.{ "SPECIFICATION", "INIT" }, .code = "E2003" },
};

const runtime_msg_rules = [_]MsgRule{
    .{ .needles = &.{ "unchanged", "not assigned", "unassigned variable" }, .code = "E3003" },
    .{ .needles = &.{ "domain", "out of bounds", "empty sequence" }, .code = "E3004" },
    .{ .needles = &.{ "type", "boolean", "not a function" }, .code = "E3005" },
    .{ .needles = &.{ "infinite", "unbounded", "cannot enumerate" }, .code = "E3006" },
    .{ .needles = &.{"choose"}, .code = "E3007" },
    .{ .needles = &.{ "division by zero", "divide by zero", "modulo" }, .code = "E3008" },
    .{ .needles = &.{ "maxSetSize", "temporal formula", "limit" }, .code = "E3009" },
};

fn match_msg_rules(rules: []const MsgRule, msg: []const u8) ?*const ErrorInfo {
    assert(msg.len <= 16 * 1024 * 1024);
    for (rules) |rule| {
        for (rule.needles) |needle| {
            if (has_icase(msg, needle)) return lookup_code(rule.code) orelse unreachable;
        }
    }
    return null;
}

/// Maps an LSP or fixer diagnostic code string to a stable RFC #15 `ErrorInfo`.
pub fn classify_lsp_code(lsp_code: []const u8, message: []const u8) *const ErrorInfo {
    assert(catalog.len > 0);
    assert(lsp_code.len <= 1024);
    if (lookup_code(lsp_code)) |direct| return direct;
    for (lsp_exact_rules) |rule| {
        if (std.mem.eql(u8, lsp_code, rule.key)) return lookup_code(rule.code) orelse unreachable;
    }
    return match_msg_rules(&lsp_msg_rules, message) orelse by_code_must("E1001");
}

/// Classifies a `CheckResult` into a stable RFC #15 `ErrorInfo` (`null` when `status == .ok`).
pub fn classify_check_result(res: *const types.CheckResult) ?*const ErrorInfo {
    assert(res.distinct <= res.generated or res.generated == 0);
    const msg = res.message orelse "";
    assert(msg.len <= 16 * 1024 * 1024);
    return switch (res.status) {
        .ok => null,
        .assumption => by_code_must("E5001"),
        .deadlock => by_code_must("E5002"),
        .invariant => by_code_must("E5003"),
        .property => by_code_must("E5004"),
        .action_property => by_code_must("E5005"),
        .assertion => by_code_must("E5006"),
        .tautology => by_code_must("E5007"),
        .parse_error => match_msg_rules(&parse_msg_rules, msg) orelse by_code_must("E1001"),
        .config_error => match_msg_rules(&config_msg_rules, msg) orelse by_code_must("E2002"),
        .runtime_error => classify_runtime_message(res, msg),
    };
}

fn classify_runtime_message(res: *const types.CheckResult, msg: []const u8) *const ErrorInfo {
    assert(res.status == .runtime_error);
    assert(msg.len <= 16 * 1024 * 1024);
    if (res.eval_code == types.eval_code_invariant and !res.eval_nested) {
        return by_code_must("E3002");
    }
    if (match_msg_rules(&runtime_msg_rules, msg)) |info| return info;
    if (res.eval_code == types.eval_code_spec or res.eval_nested) return by_code_must("E3001");
    return by_code_must("E3099");
}

/// Classifies a `conform.ConformKind` into a stable RFC #15 `ErrorInfo` (`null` when `.ok`).
pub fn classify_conform_kind(kind: conform.ConformKind) ?*const ErrorInfo {
    assert(@backingInt(kind) <= @backingInt(conform.ConformKind.runtime_error));
    const code_opt: ?*const ErrorInfo = switch (kind) {
        .ok => null,
        .init_mismatch, .step_mismatch => by_code_must("E5010"),
        .parse_error => by_code_must("E5011"),
        .limit => by_code_must("E5012"),
        .invariant_violation => by_code_must("E5003"),
        .property_violation => by_code_must("E5004"),
        .action_property_violation => by_code_must("E5005"),
        .assumption => by_code_must("E5001"),
        .runtime_error => by_code_must("E3099"),
    };
    assert((code_opt == null) == (kind == .ok));
    return code_opt;
}

/// Classifies a `trace.TraceStatus` + exit code into a stable RFC #15 `ErrorInfo`.
pub fn classify_trace_status(status: trace.TraceStatus, exit_code: u8) ?*const ErrorInfo {
    assert(@backingInt(status) <= @backingInt(trace.TraceStatus.runtime_error));
    const info: ?*const ErrorInfo = switch (status) {
        .ok => null,
        .diverged => if (exit_code == 12) by_code_must("E5003") else by_code_must("E5010"),
        .coverage_failed => by_code_must("E5013"),
        .parse_error => by_code_must("E5011"),
        .spec_error => if (exit_code == 151) by_code_must("E2002") else by_code_must("E1001"),
        .runtime_error => by_code_must("E3099"),
    };
    assert((info == null) == (status == .ok));
    return info;
}

// ---- JSON & text rendering ----

/// The canonical JSON string writer (`json_doc`), re-exported for `mcp` and `unicode_norm`.
pub const write_json_string = json_doc.write_json_string;

fn write_json_kv(
    w: *std.Io.Writer,
    prefix: []const u8,
    val: []const u8,
) std.Io.Writer.Error!void {
    try w.writeAll(prefix);
    try write_json_string(w, val);
}

fn write_json_entry_head(w: *std.Io.Writer, info: *const ErrorInfo) std.Io.Writer.Error!void {
    try write_json_kv(w, "{\"code\":", info.code);
    try write_json_kv(w, ",\"slug\":", info.slug);
    try write_json_kv(w, ",\"category\":", info.category.label());
    try w.print(",\"exit_code\":{d}", .{info.exit_code});
    try write_json_kv(w, ",\"title\":", info.title);
}

fn write_json_hints(w: *std.Io.Writer, hints: []const []const u8) std.Io.Writer.Error!void {
    try w.writeAll(",\"hints\":[");
    for (hints, 0..) |h, i| {
        if (i > 0) try w.writeByte(',');
        try write_json_string(w, h);
    }
    try w.writeByte(']');
}

/// Appends additive `"error_code"` and `"hints"` fields to an open JSON result object.
pub fn write_check_json_fields(
    w: *std.Io.Writer,
    res: *const types.CheckResult,
) std.Io.Writer.Error!void {
    assert(res.distinct <= res.generated or res.generated == 0);
    const info = classify_check_result(res) orelse return;
    assert(info.code.len == 5);
    try write_json_kv(w, ",\"error_code\":", info.code);
    try write_json_hints(w, info.hints);
}

pub fn write_explain_text(w: *std.Io.Writer, info: *const ErrorInfo) std.Io.Writer.Error!void {
    assert(info.code.len == 5);
    assert(info.hints.len >= 1);
    try w.print("{s} ({s}) - {s}\n", .{ info.code, info.slug, info.title });
    try w.print("Category:  {s}\nExit code: {d}\n\n", .{ info.category.label(), info.exit_code });
    try w.print("Summary:\n  {s}\n\n", .{info.summary});
    try w.print("Common cause:\n  {s}\n\n", .{info.cause});
    try w.print("How to fix:\n  {s}\n\n", .{info.fix});
    try w.print(
        "Bad:\n  {s}\n\nGood:\n  {s}\n\nHints:\n",
        .{ info.example_bad, info.example_good },
    );
    for (info.hints) |h| {
        try w.print("  - {s}\n", .{h});
    }
    var rel_count: u32 = 0;
    for (&catalog) |*other| {
        if (other.exit_code == info.exit_code and !std.mem.eql(u8, other.code, info.code)) {
            if (rel_count == 0) try w.writeAll("\nRelated codes sharing this exit code:\n");
            try w.print("  {s} ({s}): {s}\n", .{ other.code, other.slug, other.title });
            rel_count += 1;
        }
    }
}

pub fn write_explain_json(w: *std.Io.Writer, info: *const ErrorInfo) std.Io.Writer.Error!void {
    assert(info.code.len == 5);
    assert(info.hints.len >= 1);
    try write_json_entry_head(w, info);
    try write_json_kv(w, ",\"summary\":", info.summary);
    try write_json_kv(w, ",\"cause\":", info.cause);
    try write_json_kv(w, ",\"fix\":", info.fix);
    try write_json_kv(w, ",\"example_bad\":", info.example_bad);
    try write_json_kv(w, ",\"example_good\":", info.example_good);
    try write_json_hints(w, info.hints);
    try w.writeAll(",\"related_codes\":[");
    var first = true;
    for (&catalog) |*other| {
        if (other.exit_code == info.exit_code and !std.mem.eql(u8, other.code, info.code)) {
            if (!first) try w.writeByte(',');
            first = false;
            try write_json_string(w, other.code);
        }
    }
    try w.writeAll("]}\n");
}

pub fn write_exit_ok_text(w: *std.Io.Writer) std.Io.Writer.Error!void {
    assert(catalog.len > 0);
    assert(types.CheckStatus.ok.exit_code() == 0);
    try w.writeAll(
        "E0000 (ok) - Verification succeeded\n" ++
            "Category:  verdict\nExit code: 0\n\n" ++
            "Summary:\n  Every invariant, temporal property, assumption, and deadlock check " ++
            "passed.\n\n" ++
            "Hints:\n  - A finite check proves the configured constant bounds only; use " ++
            "`--symbolic` or `--prove` for unbounded proofs.\n",
    );
}

pub fn write_exit_ok_json(w: *std.Io.Writer) std.Io.Writer.Error!void {
    assert(catalog.len > 0);
    assert(types.CheckStatus.ok.exit_code() == 0);
    try w.writeAll(
        "{\"code\":\"E0000\",\"slug\":\"ok\",\"category\":\"verdict\",\"exit_code\":0," ++
            "\"title\":\"Verification succeeded\"," ++
            "\"summary\":\"Every invariant, property, assumption, and deadlock check passed.\"," ++
            "\"hints\":[\"Finite runs verify configured bounds; use --symbolic or --prove " ++
            "for unbounded proofs.\"],\"related_codes\":[]}\n",
    );
}

pub fn write_list_text(w: *std.Io.Writer) std.Io.Writer.Error!void {
    assert(catalog.len > 0);
    try w.writeAll("CODE   EXIT  CATEGORY  SLUG                      TITLE\n");
    var written: usize = 0;
    for (&catalog) |*entry| {
        try w.print(
            "{s}  {d:>4}  {s:<8}  {s:<24}  {s}\n",
            .{ entry.code, entry.exit_code, entry.category.label(), entry.slug, entry.title },
        );
        written += 1;
    }
    assert(written == catalog.len);
}

pub fn write_list_json(w: *std.Io.Writer) std.Io.Writer.Error!void {
    assert(catalog.len > 0);
    try w.writeAll("{\"codes\":[");
    for (&catalog, 0..) |*entry, i| {
        if (i > 0) try w.writeByte(',');
        try write_json_entry_head(w, entry);
        try w.writeByte('}');
    }
    try w.writeAll("]}\n");
    assert(catalog.len >= 30);
}

pub const explain_usage =
    \\Usage: ttla explain [options] <CODE|EXIT|SLUG|--list>
    \\
    \\Explain a tiger-tla RFC #15 error code (e.g. E4200), exit status (e.g. 12), or slug.
    \\
    \\Options:
    \\  --list, -list         list all registered error codes
    \\  -json, --json         emit structured JSON instead of plain text
    \\  --help, -help, -h     show this help
    \\
;

/// CLI entry point for `ttla explain ...`. Returns exit status (0 on success, 1 on usage error).
pub fn run_explain_cli(argv: []const []const u8, w: *std.Io.Writer) std.Io.Writer.Error!u8 {
    assert(catalog.len > 0);
    assert(argv.len < std.math.maxInt(u32));
    var list_all = false;
    var json_out = false;
    var query: ?[]const u8 = null;
    for (argv) |arg| {
        if (std.mem.eql(u8, arg, "--list") or std.mem.eql(u8, arg, "-list")) {
            list_all = true;
        } else if (std.mem.eql(u8, arg, "-json") or std.mem.eql(u8, arg, "--json")) {
            json_out = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-help") or
            std.mem.eql(u8, arg, "-h"))
        {
            try w.writeAll(explain_usage);
            return 0;
        } else if (arg.len > 0 and arg[0] == '-') {
            try w.print("Error: unsupported explain option {s}\n{s}", .{ arg, explain_usage });
            return 1;
        } else if (query == null) {
            query = arg;
        } else {
            try w.print("Error: unexpected extra argument {s}\n{s}", .{ arg, explain_usage });
            return 1;
        }
    }
    return render_explain_query(query, list_all, json_out, w);
}

fn render_explain_query(
    query: ?[]const u8,
    list_all: bool,
    json_out: bool,
    w: *std.Io.Writer,
) std.Io.Writer.Error!u8 {
    assert(catalog.len > 0);
    assert(explain_usage.len > 0);
    if (list_all or query == null) {
        if (json_out) {
            try write_list_json(w);
        } else {
            try write_list_text(w);
        }
        return 0;
    }
    const q = query.?;
    if (is_exit_ok_query(q)) {
        if (json_out) try write_exit_ok_json(w) else try write_exit_ok_text(w);
        return 0;
    }
    const info = lookup(q) orelse {
        if (json_out) {
            try w.writeAll("{\"error\":\"unknown_code\",\"query\":");
            try write_json_string(w, q);
            try w.writeAll(",\"hint\":\"Run `ttla explain --list` to see all codes.\"}\n");
        } else {
            try w.print(
                "Error: unknown error or exit code `{s}`.\n" ++
                    "Run `ttla explain --list` to view all registered codes.\n",
                .{q},
            );
        }
        return 1;
    };
    if (json_out) try write_explain_json(w, info) else try write_explain_text(w, info);
    return 0;
}

// ---- unit tests ----

const testing = std.testing;

test "error_codes: lookup by RFC #15 code, slug, and exit status" {
    const e4200 = lookup("E4200").?;
    try testing.expectEqualStrings("E4200", e4200.code);
    try testing.expectEqualStrings("undefined-symbol", e4200.slug);
    try testing.expectEqual(@as(u8, 150), e4200.exit_code);
    try testing.expectEqual(e4200, lookup("e4200").?);
    try testing.expectEqual(e4200, lookup("undefined-symbol").?);

    try testing.expectEqualStrings("E4201", lookup("E4201").?.code);
    try testing.expectEqualStrings("E4202", lookup("E4202").?.code);
    try testing.expectEqualStrings("E4203", lookup("E4203").?.code);
    try testing.expectEqualStrings("E5003", lookup("12").?.code);
    try testing.expectEqualStrings("E5002", lookup("11").?.code);
    try testing.expectEqualStrings("E5004", lookup("13").?.code);
    try testing.expectEqualStrings("E5010", lookup("20").?.code);
    try testing.expect(lookup("E9999") == null);
    try testing.expect(is_exit_ok_query("0"));
}

test "error_codes: classify CheckResult, LSP codes, conform and trace statuses" {
    const ok_res: types.CheckResult = .{ .status = .ok };
    try testing.expect(classify_check_result(&ok_res) == null);

    const inv_res: types.CheckResult = .{ .status = .invariant, .violated_name = "TypeOK" };
    try testing.expectEqualStrings("E5003", classify_check_result(&inv_res).?.code);

    const cfg_res: types.CheckResult = .{
        .status = .config_error,
        .message = "Unassigned constant Max in configuration.",
    };
    try testing.expectEqualStrings("E2004", classify_check_result(&cfg_res).?.code);

    const rt_inv: types.CheckResult = .{
        .status = .runtime_error,
        .eval_code = types.eval_code_invariant,
    };
    try testing.expectEqualStrings("E3002", classify_check_result(&rt_inv).?.code);

    const rt_dom: types.CheckResult = .{
        .status = .runtime_error,
        .message = "Function argument not in DOMAIN",
    };
    try testing.expectEqualStrings("E3004", classify_check_result(&rt_dom).?.code);

    try testing.expectEqualStrings("E4201", classify_lsp_code("arity-mismatch", "").code);
    try testing.expectEqualStrings("E4203", classify_lsp_code("missing-unchanged", "").code);
    try testing.expectEqualStrings("E2004", classify_lsp_code("unassigned-constant", "").code);
    try testing.expectEqualStrings("E5010", classify_conform_kind(.step_mismatch).?.code);
    try testing.expectEqualStrings("E5013", classify_trace_status(.coverage_failed, 23).?.code);
    try testing.expect(classify_conform_kind(.ok) == null);
    try testing.expect(classify_trace_status(.ok, 0) == null);
}

test "error_codes: explain CLI text, JSON, list, exit 0, and unknown code" {
    const gpa = testing.allocator;
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    try testing.expectEqual(@as(u8, 0), try run_explain_cli(&.{"E4200"}, &aw.writer));
    try testing.expect(std.mem.indexOf(u8, aw.written(), "E4200 (undefined-symbol)") != null);

    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 0), try run_explain_cli(&.{ "-json", "12" }, &aw.writer));
    const p12 = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer p12.deinit();
    try testing.expectEqualStrings("E5003", p12.value.object.get("code").?.string);
    try testing.expectEqual(@as(i64, 12), p12.value.object.get("exit_code").?.integer);

    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 0), try run_explain_cli(&.{ "--list", "-json" }, &aw.writer));
    const plist = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer plist.deinit();
    try testing.expect(plist.value.object.get("codes").?.array.items.len >= 30);

    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 0), try run_explain_cli(&.{ "0", "-json" }, &aw.writer));
    const p0 = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer p0.deinit();
    try testing.expectEqual(@as(i64, 0), p0.value.object.get("exit_code").?.integer);

    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 1), try run_explain_cli(&.{ "E9999", "-json" }, &aw.writer));
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"unknown_code\"") != null);

    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 0), try run_explain_cli(&.{ "-json", "24" }, &aw.writer));
    const p24 = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer p24.deinit();
    try testing.expectEqualStrings("E5014", p24.value.object.get("code").?.string);
    try testing.expectEqualStrings("quality-gate-failed", p24.value.object.get("slug").?.string);
    try testing.expectEqual(@as(i64, 24), p24.value.object.get("exit_code").?.integer);

    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 0), try run_explain_cli(&.{"24"}, &aw.writer));
    try testing.expect(std.mem.indexOf(u8, aw.written(), "E5014 (quality-gate-failed)") != null);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "ttla quality -json") != null);
}
