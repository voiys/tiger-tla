//! Stable RFC #15-aligned diagnostic and error code registry (`E1001`-`E5020`),
//! result classifiers for JSON enrichment, and `ttla explain` text/JSON renderers.
const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");
const conform = @import("conform.zig");
const trace = @import("trace.zig");

pub const Category = enum(u8) {
    parse,
    config,
    runtime,
    semantic,
    verdict,
    conform,
    usage,

    pub fn label(self: Category) []const u8 {
        assert(@intFromEnum(self) <= @intFromEnum(Category.usage));
        const name: []const u8 = switch (self) {
            .parse => "parse",
            .config => "config",
            .runtime => "runtime",
            .semantic => "semantic",
            .verdict => "verdict",
            .conform => "conform",
            .usage => "usage",
        };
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

pub const catalog = [_]ErrorInfo{
    // ---- E1xxx: Lexer, syntax, module framing, and PlusCal parse errors ----
    .{
        .code = "E1001",
        .slug = "syntax-error",
        .category = .parse,
        .exit_code = 150,
        .title = "TLA+ syntax error",
        .summary = "The parser encountered an unexpected token or malformed TLA+ construct.",
        .cause = "Invalid token order, misaligned /\\ or \\/ bullets, or missing delimiter.",
        .fix = "Align /\\ and \\/ junction columns, close delimiters, and check operators.",
        .example_bad = "Init == /\\ x = 0\n       /\\ y = 0",
        .example_good = "Init == /\\ x = 0\n        /\\ y = 0",
        .hints = &.{
            "Align every /\\ or \\/ bullet in a junction list at the exact same column.",
            "Run `ttla fix Spec.tla` to detect common syntax and Unicode issues.",
        },
    },
    .{
        .code = "E1002",
        .slug = "unterminated-comment",
        .category = .parse,
        .exit_code = 150,
        .title = "Unterminated block comment",
        .summary = "A `(* ... *)` block comment reached EOF without a matching `*)`.",
        .cause = "Missing closing `*)` or unmatched nested `(*` inside a block comment.",
        .fix = "Close every `(*` with a matching `*)` (TLA+ block comments nest).",
        .example_bad = "(* Draft note\nInit == x = 0",
        .example_good = "(* Draft note *)\nInit == x = 0",
        .hints = &.{
            "TLA+ block comments nest; ensure every `(*` has a matching `*)`.",
        },
    },
    .{
        .code = "E1003",
        .slug = "unterminated-string",
        .category = .parse,
        .exit_code = 150,
        .title = "Unterminated string literal",
        .summary = "A double-quoted string literal reached end-of-line or EOF without `\"`.",
        .cause = "Missing closing quote or unescaped backslash inside a string literal.",
        .fix = "Add the closing `\"` on the same line and escape quotes as `\\\"`.",
        .example_bad = "Init == state = \"ready",
        .example_good = "Init == state = \"ready\"",
        .hints = &.{
            "TLA+ string literals cannot span raw newlines; close `\"` on the same line.",
        },
    },
    .{
        .code = "E1004",
        .slug = "unicode-or-unexpected-char",
        .category = .parse,
        .exit_code = 150,
        .title = "Unexpected or Unicode operator character",
        .summary = "Source contains a non-ASCII operator or unexpected character outside comments.",
        .cause = "Unicode math operators or smart quotes pasted into ASCII TLA+ source.",
        .fix = "Run with `--unicode` to normalize in memory, or rewrite via `ttla fix --write`.",
        .example_bad = "Init ≜ x ∈ {0, 1} ∧ x′ = 1",
        .example_good = "Init == x \\in {0, 1} /\\ x' = 1",
        .hints = &.{
            "Pass `--unicode` to normalize RFC-5 Unicode TLA+ operators on the fly.",
            "Run `ttla fix --write Spec.tla` to convert Unicode operators to portable ASCII TLA+.",
        },
    },
    .{
        .code = "E1005",
        .slug = "missing-module-framing",
        .category = .parse,
        .exit_code = 150,
        .title = "Missing module header or closing `====` footer",
        .summary = "Module is missing `---- MODULE Name ----`, `====`, or has ``` fences.",
        .cause = "Truncated file, omitted `====` footer, or stray Markdown ``` fences.",
        .fix = "Wrap the module in `---- MODULE Name ----` and `====`, and remove ``` fences.",
        .example_bad = "EXTENDS Naturals\nVARIABLE x\nInit == x = 0",
        .example_good = "---- MODULE Spec ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\n====",
        .hints = &.{
            "Every TLA+ module must begin with `---- MODULE Name ----` and end with `====`.",
            "Run `ttla fix --write Spec.tla` to repair missing module framing.",
        },
    },
    .{
        .code = "E1006",
        .slug = "duplicate-module-header",
        .category = .parse,
        .exit_code = 150,
        .title = "Duplicate `---- MODULE` header",
        .summary = "Two `---- MODULE` headers appeared without an intervening `====` footer.",
        .cause = "Duplicated module preamble from copy-paste or LLM regeneration.",
        .fix = "Remove the duplicate `---- MODULE ... ----` line or close the first module.",
        .example_bad = "---- MODULE Foo ----\n---- MODULE Foo ----\nVARIABLE x\n====",
        .example_good = "---- MODULE Foo ----\nVARIABLE x\n====",
        .hints = &.{
            "Run `ttla fix --write Spec.tla` to strip duplicate module headers.",
        },
    },
    .{
        .code = "E1007",
        .slug = "cross-lang-operator",
        .category = .parse,
        .exit_code = 150,
        .title = "Non-TLA+ operator from another programming language",
        .summary = "Expression uses C/Python-style `&&`, `||`, `!=`, `:=`, or `==` equality.",
        .cause = "Cross-language syntax leakage in a TLA+ expression outside PlusCal.",
        .fix = "Use `/\\` (and), `\\/` (or), `/=` (not equal), and `=` (equality) in TLA+.",
        .example_bad = "Step == x != 0 && y == 1",
        .example_good = "Step == x /= 0 /\\ y = 1",
        .hints = &.{
            "In TLA+: `/\\` is AND, `\\/` is OR, `/=` is NOT EQUAL, `=` compares, `==` defines.",
            "Run `ttla fix Spec.tla` to preview automated repairs.",
        },
    },
    .{
        .code = "E1008",
        .slug = "pluscal-error",
        .category = .parse,
        .exit_code = 150,
        .title = "PlusCal syntax or translation error",
        .summary = "The embedded PlusCal algorithm failed to parse or translate to TLA+.",
        .cause = "Invalid PlusCal syntax, missing `end algorithm;`, or missing label after jump.",
        .fix = "Fix the PlusCal block and translate with `ttla pcal -stdout Spec.tla`.",
        .example_bad = "(* --algorithm A variable x = 0; begin x := 1; *)",
        .example_good = "(* --algorithm A variable x = 0; begin L1: x := 1; end algorithm; *)",
        .hints = &.{
            "Run `ttla pcal -stdout Spec.tla` to check PlusCal translation diagnostics.",
        },
    },
    .{
        .code = "E1009",
        .slug = "module-not-found",
        .category = .parse,
        .exit_code = 150,
        .title = "Referenced TLA+ module file not found",
        .summary = "An `EXTENDS` or `INSTANCE` module could not be located on disk or in stdlib.",
        .cause = "Missing module file, filename/module-name mismatch, or missing `-DTLA-Library`.",
        .fix = "Ensure `<Name>.tla` exists beside the spec or add `-DTLA-Library=DIR`.",
        .example_bad = "EXTENDS MyHelpers  \\* MyHelpers.tla not in search path",
        .example_good = "ttla -DTLA-Library=./lib Spec.tla",
        .hints = &.{
            "Pass `-DTLA-Library=dirA:dirB` (or set `TLA_LIBRARY`) for external modules.",
            "Verify the file stem matches the `MODULE Name` header exactly (case-sensitive).",
        },
    },
    .{
        .code = "E1010",
        .slug = "source-too-large",
        .category = .parse,
        .exit_code = 150,
        .title = "Source file exceeds maximum size",
        .summary = "Input `.tla` or `.cfg` file exceeds the bounded 16 MiB parser limit.",
        .cause = "Oversized generated input or binary file passed as a TLA+ spec.",
        .fix = "Split large specifications into modules and pass a valid UTF-8 `.tla` file.",
        .example_bad = "ttla huge_dump.bin",
        .example_good = "ttla Spec.tla",
        .hints = &.{
            "Confirm the input path points to a UTF-8 `.tla` source file.",
        },
    },

    // ---- E2xxx: Configuration (.cfg) errors ----
    .{
        .code = "E2001",
        .slug = "cfg-missing",
        .category = .config,
        .exit_code = 151,
        .title = "Missing `.cfg` configuration file",
        .summary = "No `.cfg` file was found for the spec and no `-config` path was provided.",
        .cause = "`<Spec>.cfg` does not exist next to `<Spec>.tla`.",
        .fix = "Create `<Spec>.cfg`, pass `-config Other.cfg`, or pass `--auto-cfg`.",
        .example_bad = "ttla Spec.tla  \\* without Spec.cfg",
        .example_good = "ttla --auto-cfg Spec.tla",
        .hints = &.{
            "Create `<Spec>.cfg` with `SPECIFICATION Spec` or `INIT Init` / `NEXT Next`.",
            "Pass `--auto-cfg` (or `ttla fix --auto-cfg --write Spec.tla`) to infer a `.cfg`.",
        },
    },
    .{
        .code = "E2002",
        .slug = "cfg-syntax-error",
        .category = .config,
        .exit_code = 151,
        .title = "Configuration file syntax error",
        .summary = "Malformed directive, constant assignment, or token in the `.cfg` file.",
        .cause = "Unknown `.cfg` keyword, missing `=` in CONSTANT, or invalid constant value.",
        .fix = "Use valid TLC `.cfg` syntax (`SPECIFICATION`, `INIT`, `NEXT`, `CONSTANT`, etc.).",
        .example_bad = "CONST Max 3",
        .example_good = "CONSTANT Max = 3",
        .hints = &.{
            "Check `.cfg` keywords: CONSTANT, INIT, NEXT, SPECIFICATION, INVARIANT, PROPERTY.",
        },
    },
    .{
        .code = "E2003",
        .slug = "cfg-missing-spec",
        .category = .config,
        .exit_code = 151,
        .title = "Configuration missing SPECIFICATION or INIT/NEXT",
        .summary = "The `.cfg` specifies neither `SPECIFICATION` nor an `INIT` + `NEXT` pair.",
        .cause = "Empty `.cfg` or `INIT` without `NEXT` (or conflicting `SPECIFICATION` + `INIT`).",
        .fix = "Declare either `SPECIFICATION Spec` or both `INIT Init` and `NEXT Next`.",
        .example_bad = "INVARIANT TypeOK",
        .example_good = "INIT Init\nNEXT Next\nINVARIANT TypeOK",
        .hints = &.{
            "Do not mix `SPECIFICATION` with `INIT`/`NEXT` in the same `.cfg`.",
        },
    },
    .{
        .code = "E2004",
        .slug = "unassigned-constant",
        .category = .config,
        .exit_code = 151,
        .title = "Unassigned `CONSTANT`",
        .summary = "A `CONSTANT` declared in the `.tla` module has no value in the `.cfg` file.",
        .cause = "Every declared constant must be assigned a finite value or model-value set.",
        .fix = "Add `CONSTANT Name = value` (or `CONSTANT Procs = {p1, p2}`) to `.cfg`.",
        .example_bad = "\\* Spec has CONSTANT N, but Spec.cfg omits N",
        .example_good = "CONSTANT N = 3",
        .hints = &.{
            "Keep constant bounds small first (2-3 nodes or integers) to avoid state explosion.",
        },
    },
    .{
        .code = "E2005",
        .slug = "cfg-undeclared-constant",
        .category = .config,
        .exit_code = 151,
        .title = "Undeclared `CONSTANT` in `.cfg`",
        .summary = "The `.cfg` assigns a `CONSTANT` name not declared in the `.tla` module.",
        .cause = "Typo in constant name or stale `.cfg` entry after editing the spec.",
        .fix = "Declare `CONSTANT Name` in the `.tla` module or fix the name in `.cfg`.",
        .example_bad = "CONSTANT MaxNodes = 3  \\* spec declares CONSTANT Nodes",
        .example_good = "CONSTANT Nodes = {n1, n2, n3}",
        .hints = &.{
            "Verify constant names match `CONSTANT`/`CONSTANTS` in the `.tla` header.",
        },
    },
    .{
        .code = "E2006",
        .slug = "cfg-undefined-ref",
        .category = .config,
        .exit_code = 151,
        .title = "Undefined operator referenced in `.cfg`",
        .summary = "An `INIT`, `NEXT`, `SPECIFICATION`, `INVARIANT`, or `PROPERTY` is undefined.",
        .cause = "Misspelled operator name in `.cfg` or operator not defined in the root module.",
        .fix = "Define the operator in the `.tla` module or correct the reference in `.cfg`.",
        .example_bad = "INVARIANT TypeOk  \\* spec defines TypeOK",
        .example_good = "INVARIANT TypeOK",
        .hints = &.{
            "Operator names in TLA+ and `.cfg` files are case-sensitive.",
        },
    },
    .{
        .code = "E2007",
        .slug = "cfg-invalid-symmetry",
        .category = .config,
        .exit_code = 151,
        .title = "Invalid `SYMMETRY` configuration",
        .summary = "The `SYMMETRY` definition does not evaluate to a valid permutation set.",
        .cause = "`SYMMETRY` used with non-model-value set or malformed `Permutations(...)`.",
        .fix = "Define `Sym == Permutations(Procs)` for model values, or use `--auto-symmetry`.",
        .example_bad = "SYMMETRY Procs",
        .example_good = "SYMMETRY Permutations(Procs)  \\* or pass --auto-symmetry",
        .hints = &.{
            "Try `--auto-symmetry` for automatic certified symmetry detection.",
        },
    },

    // ---- E3xxx: Runtime & evaluation errors ----
    .{
        .code = "E3001",
        .slug = "eval-spec-error",
        .category = .runtime,
        .exit_code = 75,
        .title = "Evaluation error in spec/action/nested expression (TLC EC 2100)",
        .summary = "Evaluating `Init`, `Next`, a constraint, or a nested expression failed.",
        .cause = "Type error, domain error, unprimed variable, or failed `CHOOSE` during search.",
        .fix = "Inspect the nested expression stack in the message and guard preconditions.",
        .example_bad = "Next == x' = Head(q) /\\ Len(q) > 0",
        .example_good = "Next == Len(q) > 0 /\\ x' = Head(q)",
        .hints = &.{
            "Place domain/emptiness guards BEFORE indexing or calling `Head`/`Tail`.",
            "Re-run without `-json` to read the full evaluation message.",
        },
    },
    .{
        .code = "E3002",
        .slug = "eval-invariant-error",
        .category = .runtime,
        .exit_code = 76,
        .title = "Evaluation error while checking an invariant (TLC EC 2111)",
        .summary = "An `INVARIANT` raised an evaluation error instead of returning a boolean.",
        .cause = "Invariant returned a non-boolean, accessed missing record key, or bad domain.",
        .fix = "Ensure every `INVARIANT` returns BOOLEAN and guards key/index lookups.",
        .example_bad = "Inv == f[k] > 0  \\* k not always in DOMAIN f",
        .example_good = "Inv == k \\in DOMAIN f => f[k] > 0",
        .hints = &.{
            "Guard record/function lookups with `k \\in DOMAIN f => ...`.",
        },
    },
    .{
        .code = "E3003",
        .slug = "unprimed-next-var",
        .category = .runtime,
        .exit_code = 75,
        .title = "Next-state variable not assigned",
        .summary = "An action produced a successor state without assigning every `VARIABLE`.",
        .cause = "A state variable was neither primed (`v' = ...`) nor listed in `UNCHANGED`.",
        .fix = "Add `UNCHANGED <<...>>` for every variable not updated by the action.",
        .example_bad = "Inc == x' = x + 1  \\* variable y omitted",
        .example_good = "Inc == x' = x + 1 /\\ UNCHANGED y",
        .hints = &.{
            "Every action disjunct must prime OR `UNCHANGED` every declared `VARIABLE`.",
        },
    },
    .{
        .code = "E3004",
        .slug = "domain-error",
        .category = .runtime,
        .exit_code = 75,
        .title = "Function application or sequence index out of domain",
        .summary = "Applied a function/sequence to a key not in its `DOMAIN` (or `Head(<<>>)`).",
        .cause = "Out-of-bounds sequence index (TLA+ sequences are 1-indexed) or missing key.",
        .fix = "Remember TLA+ sequences are 1-indexed (`1..Len(s)`) and guard with `\\in DOMAIN`.",
        .example_bad = "first == seq[0]",
        .example_good = "first == IF Len(seq) > 0 THEN seq[1] ELSE 0",
        .hints = &.{
            "TLA+ sequences are 1-indexed (`1..Len(s)`), not 0-indexed.",
        },
    },
    .{
        .code = "E3005",
        .slug = "type-mismatch",
        .category = .runtime,
        .exit_code = 75,
        .title = "Runtime value type mismatch",
        .summary = "An operator received a value of an incompatible TLA+ type.",
        .cause = "Comparing incompatible values (e.g. Int and String) or non-boolean in `/\\`.",
        .fix = "Check `TypeOK` and ensure both operands have compatible types.",
        .example_bad = "Bad == \"a\" + 1",
        .example_good = "Good == x \\in Int /\\ x + 1 > 0",
        .hints = &.{
            "Add a `TypeOK` invariant first to catch type bugs on the initial state.",
        },
    },
    .{
        .code = "E3006",
        .slug = "unbounded-quantifier",
        .category = .runtime,
        .exit_code = 75,
        .title = "Attempted to enumerate an infinite or unbounded set",
        .summary = "Model checking tried to enumerate `Nat`, `Int`, `STRING`, or huge set.",
        .cause = "Quantifying over `Nat`/`Int` or unbounded state variable without a `CONSTRAINT`.",
        .fix = "Bound domains with a finite `CONSTANT` (0..Max), `CONSTRAINT`, or `--symbolic`.",
        .example_bad = "Init == x \\in Nat",
        .example_good = "Init == x \\in 0..Max",
        .hints = &.{
            "Replace `Nat`/`Int` with a bounded range `0..Max`, or check with `--symbolic`.",
        },
    },
    .{
        .code = "E3007",
        .slug = "choose-failed",
        .category = .runtime,
        .exit_code = 75,
        .title = "`CHOOSE` found no matching element",
        .summary = "`CHOOSE x \\in S : P(x)` evaluated where no element of `S` satisfied `P`.",
        .cause = "Empty domain `S` or predicate `P` false for every element of `S`.",
        .fix = "Guard `CHOOSE` with `IF \\E x \\in S : P(x) THEN CHOOSE ... ELSE ...`.",
        .example_bad = "pick == CHOOSE x \\in S : x > 0",
        .example_good = "pick == IF \\E x \\in S : x > 0 THEN CHOOSE x \\in S : x > 0 ELSE 0",
        .hints = &.{
            "Always check `\\E x \\in S : P(x)` before `CHOOSE x \\in S : P(x)`.",
        },
    },
    .{
        .code = "E3008",
        .slug = "division-by-zero",
        .category = .runtime,
        .exit_code = 75,
        .title = "Integer division or modulus by zero",
        .summary = "Evaluated `a \\div 0` or `a % 0` (or `%` with non-positive divisor).",
        .cause = "Zero divisor in `\\div` or non-positive right operand to `%`.",
        .fix = "Guard the divisor with `d > 0` before computing `\\div` or `%`.",
        .example_bad = "q == x \\div y",
        .example_good = "q == IF y > 0 THEN x \\div y ELSE 0",
        .hints = &.{
            "In TLA+ `Naturals`/`Integers`, `%` requires a strictly positive right operand.",
        },
    },
    .{
        .code = "E3009",
        .slug = "eval-limit-exceeded",
        .category = .runtime,
        .exit_code = 255,
        .title = "Evaluation limit or unsupported temporal form",
        .summary = "Exceeded `-maxSetSize`, expression depth limit, or unsupported temporal form.",
        .cause = "Combinatorial blowup in `SUBSET S` / `[A -> B]` or complex temporal nesting.",
        .fix = "Shrink model constants, raise `-maxSetSize`, or rewrite temporal properties.",
        .example_bad = "big == SUBSET (1..30)",
        .example_good = "small == SUBSET (1..4)",
        .hints = &.{
            "Avoid materializing `SUBSET S` or `[A -> B]` for large sets; check membership.",
        },
    },
    .{
        .code = "E3099",
        .slug = "runtime-error",
        .category = .runtime,
        .exit_code = 255,
        .title = "General runtime or engine error",
        .summary = "An unexpected runtime error or inconclusive `--prove` result occurred.",
        .cause = "I/O failure, invalid checkpoint/dump path, or runtime engine exception.",
        .fix = "Inspect the `message` field for details and verify file permissions and flags.",
        .example_bad = "ttla -dump /nonexistent/dir/g.dot Spec.tla",
        .example_good = "ttla -dump /tmp/g.dot Spec.tla",
        .hints = &.{
            "Inspect the `message` field and run `ttla explain 75` for evaluation errors.",
        },
    },

    // ---- E4xxx: RFC #15 / SANY semantic & level-checking errors ----
    .{
        .code = "E4200",
        .slug = "undefined-symbol",
        .category = .semantic,
        .exit_code = 150,
        .title = "Undefined symbol (SANY name resolution)",
        .summary = "An identifier was referenced before declaration or without `EXTENDS`.",
        .cause = "Typo, missing `EXTENDS Naturals`/`Sequences`/`FiniteSets`, or forward reference.",
        .fix = "Declare the symbol before use (TLA+ requires definition order) or add `EXTENDS`.",
        .example_bad = "Init == Len(s) = 0  \\* without EXTENDS Sequences",
        .example_good = "EXTENDS Sequences\nInit == Len(s) = 0",
        .hints = &.{
            "TLA+ resolves names strictly top-to-bottom: define helpers before callers.",
            "Standard ops need `EXTENDS`: `Naturals`, `Sequences`, `FiniteSets`, `TLC`.",
        },
    },
    .{
        .code = "E4201",
        .slug = "arity-mismatch",
        .category = .semantic,
        .exit_code = 150,
        .title = "Operator arity mismatch",
        .summary = "An operator was called with the wrong number of arguments.",
        .cause = "Too few or too many arguments passed to a user or standard library operator.",
        .fix = "Match the exact parameter count of the operator declaration.",
        .example_bad = "bad == Len(s, 1)",
        .example_good = "good == Len(s)",
        .hints = &.{
            "Check the operator definition or `sany_symbol` output for expected arity.",
        },
    },
    .{
        .code = "E4202",
        .slug = "level-error",
        .category = .semantic,
        .exit_code = 150,
        .title = "TLA+ level-checking error",
        .summary = "Expression violates TLA+ constant/state/action/temporal level rules.",
        .cause = "Primed var in an `INVARIANT`, double prime `x''`, or `f[k]' = v` assignment.",
        .fix = "Use `PROPERTY [][Act]_vars` for action checks and `f' = [f EXCEPT ![k] = v]`.",
        .example_bad = "Step == f[k]' = 1",
        .example_good = "Step == f' = [f EXCEPT ![k] = 1]",
        .hints = &.{
            "`INVARIANT` takes state predicates (no primes); use `PROPERTY [][A]_v` for steps.",
            "Never write `f[k]' = v`; write `f' = [f EXCEPT ![k] = v]`.",
        },
    },
    .{
        .code = "E4203",
        .slug = "missing-unchanged",
        .category = .semantic,
        .exit_code = 150,
        .title = "Action omits `UNCHANGED` for state variable(s)",
        .summary = "An action updates some variables without priming or `UNCHANGED`-ing the rest.",
        .cause = "One or more `VARIABLES` are neither primed nor in `UNCHANGED` in an action.",
        .fix = "Add `UNCHANGED <<...>>` listing every unmodified state variable.",
        .example_bad = "VARIABLES x, y\nStep == x' = x + 1",
        .example_good = "VARIABLES x, y\nStep == x' = x + 1 /\\ UNCHANGED y",
        .hints = &.{
            "Every action disjunct in `Next` must constrain the primed value of every variable.",
        },
    },
    .{
        .code = "E4204",
        .slug = "duplicate-definition",
        .category = .semantic,
        .exit_code = 150,
        .title = "Duplicate symbol definition",
        .summary = "The same operator, variable, or constant name is defined more than once.",
        .cause = "Two top-level definitions share a name, or a `LET` binding shadows illegally.",
        .fix = "Rename one of the conflicting definitions or remove the duplicate declaration.",
        .example_bad = "Init == x = 0\nInit == x = 1",
        .example_good = "Init == x = 0",
        .hints = &.{
            "Ensure every top-level `VARIABLE`, `CONSTANT`, and operator name is unique.",
        },
    },
    .{
        .code = "E4205",
        .slug = "unknown-module",
        .category = .semantic,
        .exit_code = 150,
        .title = "Unknown extended or instanced module",
        .summary = "`EXTENDS` or `INSTANCE` names a module not in stdlib or the workspace.",
        .cause = "Misspelled standard module name (e.g. `Natural` vs `Naturals`) or missing file.",
        .fix = "Use standard names (`Naturals`, `Integers`, `Sequences`, `FiniteSets`, `TLC`).",
        .example_bad = "EXTENDS Natural, Sequence",
        .example_good = "EXTENDS Naturals, Sequences",
        .hints = &.{
            "Standard TLA+ modules are plural: `Naturals`, `Integers`, `Sequences`, `FiniteSets`.",
        },
    },

    // ---- E5xxx: Model checking verdicts, conformance, and CLI usage ----
    .{
        .code = "E5001",
        .slug = "assumption-failed",
        .category = .verdict,
        .exit_code = 10,
        .title = "`ASSUME` failed",
        .summary = "A module `ASSUME` or `ASSUMPTION` evaluated to `FALSE` under `.cfg` constants.",
        .cause = "Assigned `CONSTANT` values in `.cfg` violate the module's stated assumptions.",
        .fix = "Adjust `.cfg` constant assignments so every `ASSUME` evaluates to `TRUE`.",
        .example_bad = "ASSUME N > 0  \\* with CONSTANT N = 0 in .cfg",
        .example_good = "CONSTANT N = 2",
        .hints = &.{
            "Check `ASSUME` clauses against your `.cfg` `CONSTANT` assignments.",
        },
    },
    .{
        .code = "E5002",
        .slug = "deadlock",
        .category = .verdict,
        .exit_code = 11,
        .title = "Deadlock reached",
        .summary = "Reached a state from which no `Next` action is enabled.",
        .cause = "Genuine protocol deadlock, OR a terminating system checked with deadlock on.",
        .fix = "Fix the missing transition/guard, or add `-deadlock` / `CHECK_DEADLOCK FALSE`.",
        .example_bad = "ttla TerminatingSpec.tla  \\* deadlock check on by default",
        .example_good = "ttla -deadlock TerminatingSpec.tla",
        .hints = &.{
            "For terminating specs, pass `-deadlock` or add `CHECK_DEADLOCK FALSE` to `.cfg`.",
            "Re-run with `--diff-trace` to see the exact state where all actions are disabled.",
        },
    },
    .{
        .code = "E5003",
        .slug = "invariant-violated",
        .category = .verdict,
        .exit_code = 12,
        .title = "Safety invariant violated",
        .summary = "A reachable state falsified a `.cfg` `INVARIANT` (or `--prove` found a CTI).",
        .cause = "Missing guard, race condition, or overly strong/buggy invariant predicate.",
        .fix = "Inspect the counterexample with `--diff-trace` and tighten guards or fix the bug.",
        .example_bad = "Step == x <= Max /\\ x' = x + 1  \\* allows x = Max + 1",
        .example_good = "Step == x < Max /\\ x' = x + 1",
        .hints = &.{
            "Re-run without `-json` using `--diff-trace` to inspect the shortest counterexample.",
            "For `--prove`, check whether the CTI is reachable (real bug) or needs strengthening.",
        },
    },
    .{
        .code = "E5004",
        .slug = "property-violated",
        .category = .verdict,
        .exit_code = 13,
        .title = "Temporal property (liveness) violated",
        .summary = "Found an infinite (lasso) or stuttering behavior violating a `PROPERTY`.",
        .cause = "Missing fairness (`WF_vars`/`SF_vars`) in `Spec`, livelock cycle, or starvation.",
        .fix = "Add `WF_vars(Act)` / `SF_vars(Act)` to `Spec` or eliminate the livelock cycle.",
        .example_bad = "Spec == Init /\\ [][Next]_vars  \\* no fairness -> stuttering fails <>Done",
        .example_good = "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Next)",
        .hints = &.{
            "Without `WF_vars`/`SF_vars`, infinite stuttering violates every `<>P` property.",
            "Inspect `loop_to` and re-run with `--diff-trace` to inspect the lasso cycle.",
        },
    },
    .{
        .code = "E5005",
        .slug = "action-property-violated",
        .category = .verdict,
        .exit_code = 13,
        .title = "Action property violated",
        .summary = "A reachable transition falsified a `[][A]_v` action property.",
        .cause = "Some step changed variables in a way forbidden by the action property.",
        .fix = "Inspect the two-state counterexample with `--diff-trace` and fix the action.",
        .example_bad = "Monotonic == [][x' >= x]_x  \\* violated by Reset == x' = 0",
        .example_good = "Monotonic == [][x' >= x \\/ x' = 0]_x",
        .hints = &.{
            "Re-run with `--diff-trace` to see the exact pre-state and post-state of the step.",
        },
    },
    .{
        .code = "E5006",
        .slug = "assertion-failed",
        .category = .verdict,
        .exit_code = 14,
        .title = "`Assert(...)` failed",
        .summary = "An explicit `TLC!Assert(cond, msg)` evaluated to `FALSE`.",
        .cause = "The asserted condition did not hold during state exploration.",
        .fix = "Inspect the assertion message and counterexample trace.",
        .example_bad = "Assert(x >= 0, \"x went negative\")",
        .example_good = "Guard x > 0 before decrementing x",
        .hints = &.{
            "Inspect `message` and re-run with `--diff-trace` to see the counterexample.",
        },
    },
    .{
        .code = "E5007",
        .slug = "tautology",
        .category = .verdict,
        .exit_code = 77,
        .title = "Temporal property is a tautology",
        .summary = "A `PROPERTY` simplifies to `TRUE` unconditionally and can never fail.",
        .cause = "Vacuous implication or redundant temporal formula in `.cfg` `PROPERTY`.",
        .fix = "Verify the temporal property actually constrains the behaviors of interest.",
        .example_bad = "Prop == [](P => P)",
        .example_good = "Prop == [](Requested => <>Granted)",
        .hints = &.{
            "Check for vacuous implications (`FALSE => ...`) or tautological temporal formulas.",
        },
    },
    .{
        .code = "E5010",
        .slug = "trace-diverged",
        .category = .conform,
        .exit_code = 20,
        .title = "Execution trace diverges from specification",
        .summary = "An observed log state or action has no matching initial state or `Next` step.",
        .cause = "Implementation bug, missing spec transition, or unlogged intermediate steps.",
        .fix = "Check `diffs`/`diverged_line`; use `--max-hidden-steps N` for unlogged steps.",
        .example_bad = "ttla --trace run.ndjson Spec.tla  \\* diverges at line 4",
        .example_good = "ttla --trace run.ndjson --max-hidden-steps 2 Spec.tla",
        .hints = &.{
            "Check `diverged_line` and `diffs` to compare observed vs expected variable values.",
            "If implementation skips logging internal steps, pass `--max-hidden-steps N`.",
        },
    },
    .{
        .code = "E5011",
        .slug = "trace-parse-error",
        .category = .conform,
        .exit_code = 21,
        .title = "Trace file unreadable or malformed JSON/NDJSON",
        .summary = "Could not open or parse the execution trace input.",
        .cause = "Missing trace file, invalid JSON syntax, or non-object trace record.",
        .fix = "Provide valid NDJSON (one JSON object per line) or a JSON array of objects.",
        .example_bad = "{x: 1}",
        .example_good = "{\"x\": 1}",
        .hints = &.{
            "Each NDJSON line must be a valid JSON object with quoted keys.",
        },
    },
    .{
        .code = "E5012",
        .slug = "conform-limit",
        .category = .conform,
        .exit_code = 22,
        .title = "Trace conformance candidate state limit exceeded",
        .summary = "Too many spec states remained consistent with partial trace observations.",
        .cause = "Under-constrained partial observations causing exponential candidate fan-out.",
        .fix = "Log more state variables/action names per line or raise `-limit N`.",
        .example_bad = "ttla conform Spec.tla sparse.ndjson",
        .example_good = "ttla conform -limit 500000 Spec.tla trace.ndjson",
        .hints = &.{
            "Include `\"action\"` labels or more observed variables to narrow candidate states.",
        },
    },
    .{
        .code = "E5013",
        .slug = "trace-coverage-failed",
        .category = .conform,
        .exit_code = 23,
        .title = "Trace coverage gate failed",
        .summary = "Trace matched the spec but failed an explicit coverage or stutter gate.",
        .cause = "Uncovered `Next` action, missing observed field, or excess stuttering steps.",
        .fix = "Inspect `missing_actions`/`missing_fields`/`stutter_count` and expand test trace.",
        .example_bad = "ttla --trace short.ndjson --require-all-actions Spec.tla",
        .example_good = "Exercise every spec action in the trace or adjust coverage flags.",
        .hints = &.{
            "Check `missing_actions` and `missing_fields` in the JSON output.",
        },
    },
    .{
        .code = "E5014",
        .slug = "quality-gate-failed",
        .category = .verdict,
        .exit_code = 24,
        .title = "Quality, vacuity, mutation, or suite gate failed",
        .summary = "A `quality`, `mutate`, `--vacuity`, `--observation`, or `suite` " ++
            "verification gate failed.",
        .cause = "Vacuous invariant, dead `Init`/`Next` action, unreachable observation, " ++
            "low mutation score, or suite case mismatch.",
        .fix = "Inspect `-json` output to find the failed invariant, dead action, " ++
            "surviving mutant, or mismatched suite case.",
        .example_bad = "ttla quality Spec.tla  \\* vacuous invariant or dead action",
        .example_good = "ttla quality --observation Done -json Spec.tla",
        .hints = &.{
            "Run `ttla quality -json Spec.tla` or `ttla mutate -json Spec.tla` for gate details.",
            "Run `ttla suite -json suite.json` to inspect failing suite cases and expectations.",
        },
    },
    .{
        .code = "E5020",
        .slug = "cli-usage-error",
        .category = .usage,
        .exit_code = 1,
        .title = "Command-line usage error",
        .summary = "Invalid CLI option, missing argument value, or wrong argument count.",
        .cause = "Unknown flag, non-numeric argument, or missing input `.tla` path.",
        .fix = "Run `ttla --help` or `ttla skill` to review valid flags and subcommands.",
        .example_bad = "ttla -workers 0 Spec.tla",
        .example_good = "ttla -workers auto Spec.tla",
        .hints = &.{
            "Run `ttla --help` for CLI flags or `ttla skill` for the complete agent guide.",
        },
    },
};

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

/// Looks up the primary error entry associated with a process exit code.
pub fn lookup_exit_code(exit_code: u8) ?*const ErrorInfo {
    assert(catalog.len > 0);
    if (exit_code == 0) return null;
    const primary_code: ?[]const u8 = switch (exit_code) {
        1 => "E5020",
        10 => "E5001",
        11 => "E5002",
        12 => "E5003",
        13 => "E5004",
        14 => "E5006",
        20 => "E5010",
        21 => "E5011",
        22 => "E5012",
        23 => "E5013",
        24 => "E5014",
        75 => "E3001",
        76 => "E3002",
        77 => "E5007",
        150 => "E1001",
        151 => "E2002",
        255 => "E3099",
        else => null,
    };
    const code = primary_code orelse return null;
    const found = lookup_code(code);
    assert(found != null);
    return found;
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
    comptime assert(code.len == 5 and code[0] == 'E');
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

/// Maps an LSP or fixer diagnostic code string to a stable RFC #15 `ErrorInfo`.
pub fn classify_lsp_code(lsp_code: []const u8, message: []const u8) *const ErrorInfo {
    assert(catalog.len > 0);
    assert(lsp_code.len <= 1024);
    if (lookup_code(lsp_code)) |direct| return direct;
    if (std.mem.eql(u8, lsp_code, "unterminated-comment")) return by_code_must("E1002");
    if (std.mem.eql(u8, lsp_code, "unterminated-string")) return by_code_must("E1003");
    if (std.mem.eql(u8, lsp_code, "unexpected-char")) return by_code_must("E1004");
    if (std.mem.eql(u8, lsp_code, "pluscal-error")) return by_code_must("E1008");
    if (std.mem.eql(u8, lsp_code, "unknown-module")) return by_code_must("E4205");
    if (std.mem.eql(u8, lsp_code, "arity-mismatch")) return by_code_must("E4201");
    if (std.mem.eql(u8, lsp_code, "missing-unchanged")) return by_code_must("E4203");
    if (std.mem.eql(u8, lsp_code, "cfg-syntax-error")) return by_code_must("E2002");
    if (std.mem.eql(u8, lsp_code, "cfg-undeclared-constant")) return by_code_must("E2005");
    if (std.mem.eql(u8, lsp_code, "cfg-undefined-ref")) return by_code_must("E2006");
    if (std.mem.eql(u8, lsp_code, "unassigned-constant")) return by_code_must("E2004");
    if (has_icase(message, "undefined")) return by_code_must("E4200");
    if (has_icase(message, "level") or has_icase(message, "prime")) return by_code_must("E4202");
    if (has_icase(message, "duplicate")) return by_code_must("E4204");
    return by_code_must("E1001");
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
        .parse_error => classify_parse_message(msg),
        .config_error => classify_config_message(msg),
        .runtime_error => classify_runtime_message(res, msg),
    };
}

fn classify_parse_message(msg: []const u8) *const ErrorInfo {
    assert(catalog.len > 0);
    assert(msg.len <= 16 * 1024 * 1024);
    if (has_icase(msg, "cannot find") or has_icase(msg, "FileNotFound") or
        has_icase(msg, "not found")) return by_code_must("E1009");
    if (has_icase(msg, "arity")) return by_code_must("E4201");
    if (has_icase(msg, "undefined") or has_icase(msg, "unknown identifier") or
        has_icase(msg, "unknown operator")) return by_code_must("E4200");
    if (has_icase(msg, "level") or has_icase(msg, "primed")) return by_code_must("E4202");
    if (has_icase(msg, "duplicate")) return by_code_must("E4204");
    if (has_icase(msg, "pluscal")) return by_code_must("E1008");
    if (has_icase(msg, "SourceTooLarge")) return by_code_must("E1010");
    if (has_icase(msg, "unterminated comment")) return by_code_must("E1002");
    if (has_icase(msg, "unterminated string")) return by_code_must("E1003");
    if (has_icase(msg, "unicode") or has_icase(msg, "unexpected char")) {
        return by_code_must("E1004");
    }
    return by_code_must("E1001");
}

fn classify_config_message(msg: []const u8) *const ErrorInfo {
    assert(catalog.len > 0);
    assert(msg.len <= 16 * 1024 * 1024);
    if (has_icase(msg, "no configuration") or has_icase(msg, "cannot open") or
        has_icase(msg, "FileNotFound")) return by_code_must("E2001");
    if (has_icase(msg, "unassigned") or has_icase(msg, "no value") or
        has_icase(msg, "missing constant")) return by_code_must("E2004");
    if (has_icase(msg, "undeclared")) return by_code_must("E2005");
    if (has_icase(msg, "undefined") or has_icase(msg, "unknown operator") or
        has_icase(msg, "not defined")) return by_code_must("E2006");
    if (has_icase(msg, "symmetry")) return by_code_must("E2007");
    if (has_icase(msg, "SPECIFICATION") or has_icase(msg, "INIT")) return by_code_must("E2003");
    return by_code_must("E2002");
}

fn classify_runtime_message(res: *const types.CheckResult, msg: []const u8) *const ErrorInfo {
    assert(res.status == .runtime_error);
    assert(msg.len <= 16 * 1024 * 1024);
    if (res.eval_code == types.eval_code_invariant and !res.eval_nested) {
        return by_code_must("E3002");
    }
    if (has_icase(msg, "unchanged") or has_icase(msg, "not assigned") or
        has_icase(msg, "unassigned variable")) return by_code_must("E3003");
    if (has_icase(msg, "domain") or has_icase(msg, "out of bounds") or
        has_icase(msg, "empty sequence")) return by_code_must("E3004");
    if (has_icase(msg, "type") or has_icase(msg, "boolean") or
        has_icase(msg, "not a function")) return by_code_must("E3005");
    if (has_icase(msg, "infinite") or has_icase(msg, "unbounded") or
        has_icase(msg, "cannot enumerate")) return by_code_must("E3006");
    if (has_icase(msg, "choose")) return by_code_must("E3007");
    if (has_icase(msg, "division by zero") or has_icase(msg, "divide by zero") or
        has_icase(msg, "modulo")) return by_code_must("E3008");
    if (has_icase(msg, "maxSetSize") or has_icase(msg, "temporal formula") or
        has_icase(msg, "limit")) return by_code_must("E3009");
    if (res.eval_code == types.eval_code_spec or res.eval_nested) return by_code_must("E3001");
    return by_code_must("E3099");
}

/// Classifies a `conform.ConformKind` into a stable RFC #15 `ErrorInfo` (`null` when `.ok`).
pub fn classify_conform_kind(kind: conform.ConformKind) ?*const ErrorInfo {
    assert(@intFromEnum(kind) <= @intFromEnum(conform.ConformKind.runtime_error));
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
    assert(@intFromEnum(status) <= @intFromEnum(trace.TraceStatus.runtime_error));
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

pub fn write_json_string(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    assert(s.len < std.math.maxInt(u32));
    try w.writeByte('"');
    var visited: usize = 0;
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x08 => try w.writeAll("\\b"),
            0x0c => try w.writeAll("\\f"),
            else => if (c < 0x20) try w.print("\\u{x:0>4}", .{c}) else try w.writeByte(c),
        }
        visited += 1;
    }
    assert(visited == s.len);
    try w.writeByte('"');
}

/// Appends additive `"error_code"` and `"hints"` fields to an open JSON result object.
pub fn write_check_json_fields(
    w: *std.Io.Writer,
    res: *const types.CheckResult,
) std.Io.Writer.Error!void {
    assert(res.distinct <= res.generated or res.generated == 0);
    const info = classify_check_result(res) orelse return;
    assert(info.code.len == 5);
    try w.writeAll(",\"error_code\":");
    try write_json_string(w, info.code);
    try w.writeAll(",\"hints\":[");
    for (info.hints, 0..) |h, i| {
        if (i > 0) try w.writeByte(',');
        try write_json_string(w, h);
    }
    try w.writeByte(']');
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
    try w.writeAll("{\"code\":");
    try write_json_string(w, info.code);
    try w.writeAll(",\"slug\":");
    try write_json_string(w, info.slug);
    try w.writeAll(",\"category\":");
    try write_json_string(w, info.category.label());
    try w.print(",\"exit_code\":{d},\"title\":", .{info.exit_code});
    try write_json_string(w, info.title);
    try w.writeAll(",\"summary\":");
    try write_json_string(w, info.summary);
    try w.writeAll(",\"cause\":");
    try write_json_string(w, info.cause);
    try w.writeAll(",\"fix\":");
    try write_json_string(w, info.fix);
    try w.writeAll(",\"example_bad\":");
    try write_json_string(w, info.example_bad);
    try w.writeAll(",\"example_good\":");
    try write_json_string(w, info.example_good);
    try w.writeAll(",\"hints\":[");
    for (info.hints, 0..) |h, i| {
        if (i > 0) try w.writeByte(',');
        try write_json_string(w, h);
    }
    try w.writeAll("],\"related_codes\":[");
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
        try w.writeAll("{\"code\":");
        try write_json_string(w, entry.code);
        try w.writeAll(",\"slug\":");
        try write_json_string(w, entry.slug);
        try w.writeAll(",\"category\":");
        try write_json_string(w, entry.category.label());
        try w.print(",\"exit_code\":{d},\"title\":", .{entry.exit_code});
        try write_json_string(w, entry.title);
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
