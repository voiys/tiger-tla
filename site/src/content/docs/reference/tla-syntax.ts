import { defineDoc, md, table } from "../support.ts";

/**
 * Every row below was evaluated by tiger-tla 0.9.0 in a spec whose `ASSUME`
 * states the example, so a wrong row would have failed the run.
 */
const rows = (items: ReadonlyArray<readonly [string, string, string]>): string =>
  table(
    ["Syntax", "Meaning", "Example"],
    items.map(([syntax, meaning, example]) => [`\`${syntax}\``, meaning, example === "" ? "" : `\`${example}\``]),
  );

export const tlaSyntax = defineDoc({
  quadrant: "reference",
  slug: "tla-syntax",
  title: "TLA+ and .cfg quick reference",
  description:
    "Lookup tables for TLA+ as tiger-tla reads it: logic, sets, functions, records, sequences, actions and temporal operators, plus every .cfg directive and value.",
  directAnswer:
    "This page lists the TLA+ syntax tiger-tla accepts, in ASCII form, with one evaluated example per row: module structure, logic, sets, functions, records, sequences, actions and temporal operators. The second half lists every directive of the `.cfg` configuration file, such as `INVARIANT`, `CONSTANT` and `CHECK_DEADLOCK`, and the value forms a constant can take.",
  keywords: ["tla+", "syntax", "operators", "cheat sheet", "cfg", "configuration", "invariant", "constant", "except", "quantifier", "temporal"],
  order: 2,
  relatedPaths: ["/docs/reference/cli", "/docs/tutorials/first-spec", "/learn/01-states", "/docs/guides/pluscal"],
  sections: [
    {
      heading: "Module structure",
      body: md`
\`\`\`tla
---- MODULE Name ----
EXTENDS Integers, Sequences

CONSTANTS N, Procs
ASSUME N \in Nat

VARIABLES x, q

Init == x = 0 /\ q = <<>>
Next == x < N /\ x' = x + 1 /\ UNCHANGED q
====
\`\`\`

${rows([
  ["---- MODULE Name ----", "Module header. At least four dashes on each side. The file is `Name.tla`.", ""],
  ["====", "End of module. At least four equals signs.", ""],
  ["EXTENDS A, B", "Import all definitions of modules A and B.", "EXTENDS Integers, TLC"],
  ["CONSTANT C / CONSTANTS C, D", "Declare parameters, assigned in the `.cfg`.", "CONSTANTS N, Procs"],
  ["VARIABLE v / VARIABLES v, w", "Declare state variables.", "VARIABLES x, q"],
  ["ASSUME P", "Constant-level assumption, checked before the search. False: exit code 10.", "ASSUME N \\in Nat"],
  ["I == INSTANCE M WITH c <- e", "Named instance of module M with substitutions. Use as `I!Op`.", "U == INSTANCE Util WITH K <- 2"],
  ["LOCAL Op == e", "Definition not exported to modules that extend this one.", "LOCAL Hidden == 7"],
  ["\\* text", "Comment to the end of the line.", ""],
  ["(* text *)", "Block comment. Also where a PlusCal algorithm lives.", ""],
])}
`,
    },
    {
      heading: "Definitions",
      body: md`
${rows([
  ["Op == e", "Define a name.", "Limit == 3"],
  ["Op(a, b) == e", "Operator with parameters.", "Max(a, b) == IF a >= b THEN a ELSE b"],
  ["f[x \\in S] == e", "Function definition; may refer to itself.", "Fact[n \\in 0..5] == IF n = 0 THEN 1 ELSE n * Fact[n - 1]"],
  ["RECURSIVE Op(_)", "Declare a recursive operator before defining it.", "RECURSIVE Sum(_)"],
  ["Op(F(_), v) == e", "Operator taking an operator argument.", "Apply(F(_), v) == F(v)"],
  ["LAMBDA v : e", "Anonymous operator, as an argument only.", "Apply(LAMBDA v : v * v, 3)"],
  ["a ++ b == e", "Define an infix operator symbol.", "a ++ b == a + b + 1"],
  ["LET d == e IN body", "Local definitions.", "LET two == 2 IN two * n"],
])}
`,
    },
    {
      heading: "Logic",
      body: md`
${rows([
  ["TRUE, FALSE", "Boolean constants.", "BOOLEAN = {TRUE, FALSE}"],
  ["A /\\ B", "And. Also `\\land`. Lines that each start with `/\\ P` form one conjunction.", "x = 0 /\\ y = 0"],
  ["A \\/ B", "Or. Also `\\lor`.", "x = 0 \\/ x = 1"],
  ["~A", "Not. Also `\\lnot`, `\\neg`.", "~(x = 0)"],
  ["A => B", "Implies.", "x > 0 => y > 0"],
  ["A <=> B", "If and only if. Also `\\equiv`.", "(x = 0) <=> (y = 0)"],
  ["a = b, a # b", "Equal, not equal. `/=` is the same as `#`.", "x # 5"],
  ["\\A v \\in S : P", "For all.", "\\A n \\in 1..3 : n > 0"],
  ["\\E v \\in S : P", "There exists.", "\\E n \\in 1..3 : n = 2"],
  ["\\A a, b \\in S : P", "Several variables over one set.", "\\A i, j \\in 1..2 : i + j > 1"],
  ["\\A a \\in S, b \\in T : P", "Several variables over different sets.", "\\A i \\in 1..2, j \\in 3..4 : i < j"],
  ["\\E <<a, b>> \\in S : P", "Bind the components of a tuple.", "\\E <<i, j>> \\in {<<1, 2>>} : i < j"],
  ["CHOOSE v \\in S : P", "Some fixed element of S satisfying P.", "CHOOSE n \\in 1..3 : n > 2"],
  ["IF c THEN a ELSE b", "Conditional expression.", "IF a >= b THEN a ELSE b"],
  ["CASE c1 -> a [] c2 -> b [] OTHER -> d", "Multi-way conditional.", "CASE n > 0 -> 1 [] n < 0 -> -1 [] OTHER -> 0"],
])}
`,
    },
    {
      heading: "Integers",
      body: md`
From \`EXTENDS Naturals\` or \`EXTENDS Integers\`.

${rows([
  ["a + b, a - b, a * b", "Add, subtract, multiply.", "2 * 3 = 6"],
  ["a \\div b", "Integer division, rounded down.", "7 \\div 2 = 3"],
  ["a % b", "Remainder.", "7 % 2 = 1"],
  ["a ^ b", "Power.", "2 ^ 3 = 8"],
  ["-a", "Negation (`Integers`).", "-1 < 0"],
  ["a < b, a > b", "Strict comparison.", "1 < 2"],
  ["a <= b, a >= b", "Comparison. Also `=<`, `\\leq`, `\\geq`.", "2 >= 1"],
  ["a..b", "The set of integers from a to b.", "1..3 = {1, 2, 3}"],
  ["Nat, Int", "All naturals, all integers. For membership tests, not enumeration.", "3 \\in Nat"],
])}
`,
    },
    {
      heading: "Sets",
      body: md`
\`Cardinality\` and \`IsFiniteSet\` come from \`EXTENDS FiniteSets\`.

${rows([
  ["{a, b, c}", "Set of the listed values. `{}` is the empty set.", "{1, 2, 3}"],
  ["x \\in S, x \\notin S", "Membership.", "2 \\in {1, 2}"],
  ["S \\cup T", "Union. Also `\\union`.", "{1, 2} \\cup {3} = {1, 2, 3}"],
  ["S \\cap T", "Intersection. Also `\\intersect`.", "{1, 2} \\cap {2, 3} = {2}"],
  ["S \\ T", "Difference.", "{1, 2} \\ {2} = {1}"],
  ["S \\subseteq T", "Subset or equal.", "{1} \\subseteq {1, 2}"],
  ["{v \\in S : P}", "Filter.", "{n \\in 1..4 : n % 2 = 0} = {2, 4}"],
  ["{e : v \\in S}", "Map.", "{n * 2 : n \\in 1..2} = {2, 4}"],
  ["SUBSET S", "Set of all subsets.", "SUBSET {1, 2} = {{}, {1}, {2}, {1, 2}}"],
  ["UNION S", "Union of a set of sets.", "UNION {{1}, {2}} = {1, 2}"],
  ["S \\X T", "Set of pairs.", "{1, 2} \\X {3} = {<<1, 3>>, <<2, 3>>}"],
  ["Cardinality(S)", "Number of elements.", "Cardinality({1, 2, 3}) = 3"],
  ["BOOLEAN, STRING", "The two Booleans; all strings (membership only).", "\"a\" \\in STRING"],
])}
`,
    },
    {
      heading: "Functions",
      body: md`
${rows([
  ["[v \\in S |-> e]", "Function with domain S.", "[n \\in 1..2 |-> n * n]"],
  ["f[a]", "Application.", "[n \\in 1..2 |-> n * n][2] = 4"],
  ["DOMAIN f", "Domain of f.", "DOMAIN [n \\in 1..2 |-> n] = 1..2"],
  ["[S -> T]", "Set of all functions from S to T.", "[1..2 -> {0}]"],
  ["[f EXCEPT ![a] = e]", "f with one value replaced.", "[f EXCEPT ![1] = 5]"],
  ["@", "Inside EXCEPT: the old value.", "[f EXCEPT ![1] = @ + 1]"],
  ["[f EXCEPT ![a][b] = e]", "Nested replacement.", "[g EXCEPT ![1][2] = 9]"],
  ["[a \\in S, b \\in T |-> e]", "Function of two arguments, applied as `f[a, b]`.", "[i \\in {1, 2}, j \\in {3} |-> i + j][1, 3] = 4"],
  ["a :> b", "One-point function (`EXTENDS TLC`).", "(1 :> \"a\")[1] = \"a\""],
  ["f @@ g", "Merge; f wins on shared keys (`EXTENDS TLC`).", "(1 :> \"a\" @@ 2 :> \"b\")[2] = \"b\""],
])}
`,
    },
    {
      heading: "Records",
      body: md`
${rows([
  ["[a |-> 1, b |-> 2]", "Record with fields a and b.", "[a |-> 1, b |-> 2]"],
  ["r.a", "Field access.", "[a |-> 1, b |-> 2].a = 1"],
  ["[a: S, b: T]", "Set of all records with a in S and b in T.", "[a: {1}, b: {2}]"],
  ["[r EXCEPT !.a = e]", "r with one field replaced.", "[[a |-> 1] EXCEPT !.a = 2].a = 2"],
  ["[r EXCEPT !.a.b = e]", "Nested field replacement.", "[r EXCEPT !.pos.x = 2]"],
])}
`,
    },
    {
      heading: "Tuples and sequences",
      body: md`
Sequence operators come from \`EXTENDS Sequences\`. Indexing starts at 1.

${rows([
  ["<<a, b>>", "Tuple or sequence. `<<>>` is empty.", "<<1, 2>>"],
  ["s[i]", "The i-th element.", "<<1, 2>>[1] = 1"],
  ["Len(s)", "Length.", "Len(<<1, 2>>) = 2"],
  ["Head(s), Tail(s)", "First element; everything after it.", "Tail(<<1, 2>>) = <<2>>"],
  ["Append(s, e)", "Add an element at the end.", "Append(<<1>>, 2) = <<1, 2>>"],
  ["s \\o t", "Concatenation.", "<<1>> \\o <<2>> = <<1, 2>>"],
  ["SubSeq(s, m, n)", "Elements m through n.", "SubSeq(<<1, 2, 3>>, 2, 3) = <<2, 3>>"],
  ["SelectSeq(s, Test)", "Elements that pass a test.", "SelectSeq(<<1, 2, 3>>, LAMBDA v : v > 1) = <<2, 3>>"],
  ["Seq(S)", "All finite sequences over S (membership only).", "<<1, 2>> \\in Seq(1..2)"],
  ["\"text\"", "String literal.", "\"ab\" # \"cd\""],
])}
`,
    },
    {
      heading: "Actions",
      body: md`
An action is a formula over the current state and the next state.

${rows([
  ["v'", "The value of v in the next state.", "x' = x + 1"],
  ["UNCHANGED v", "`v' = v`. Takes a tuple for several variables.", "UNCHANGED <<x, q>>"],
  ["[A]_v", "A, or a step that leaves v unchanged.", "[Next]_vars"],
  ["<<A>>_v", "A, and v changes.", "<<Inc>>_x"],
  ["ENABLED A", "Some next state satisfies A.", "x < 2 => ENABLED Inc"],
])}
`,
    },
    {
      heading: "Temporal operators",
      body: md`
Used in the formula named by \`SPECIFICATION\` and in \`PROPERTY\` entries.

${rows([
  ["[]P", "P holds in every state of the behaviour.", "[]TypeOK"],
  ["<>P", "P holds in some state.", "<>(x = Limit)"],
  ["P ~> Q", "Whenever P holds, Q holds then or later.", "(x = 0) ~> (x = Limit)"],
  ["<>[]P", "Eventually P holds forever.", "<>[](x = Limit)"],
  ["[]<>P", "P holds infinitely often.", "[]<>(owner = None)"],
  ["[][A]_v", "Every step is an A step or leaves v unchanged.", "[][x' >= x]_vars"],
  ["WF_v(A)", "Weak fairness: A cannot stay enabled forever without happening.", "WF_vars(Next)"],
  ["SF_v(A)", "Strong fairness: A cannot be enabled infinitely often without happening.", "SF_vars(Work(p))"],
  ["Init /\\ [][Next]_v /\\ F", "The usual shape of a specification with fairness F.", "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Next)"],
])}
`,
    },
    {
      heading: "Standard modules",
      body: md`
${table(
  ["Module", "Provides"],
  [
    ["`Naturals`", "`Nat`, `+ - * ^ \\div %`, comparisons, `..`"],
    ["`Integers`", "Everything in `Naturals`, plus `Int` and unary minus"],
    ["`Reals`", "`Real`, and `/` where the result is an integer. A non-integer result is an evaluation error."],
    ["`Sequences`", "`Seq`, `Len`, `Head`, `Tail`, `Append`, `\\o`, `SubSeq`, `SelectSeq`"],
    ["`FiniteSets`", "`Cardinality`, `IsFiniteSet`"],
    ["`Bags`", "Multisets"],
    ["`TLC`", "`Print`, `PrintT`, `Assert`, `ToString`, `:>`, `@@`, `Permutations`, `TLCGet`"],
    ["CommunityModules", "`FiniteSetsExt`, `SequencesExt`, `Functions`, `Folds`, `Bitwise` and others, built into the binary"],
    ["`TLAPS`", "Proof-system definitions, so modules written for TLAPS load"],
  ],
)}
`,
    },
    {
      heading: "Configuration file directives",
      body: md`
The \`.cfg\` file names what to check. Directives may appear in any order. Plural forms take the same arguments as singular ones and several names may follow one keyword.

\`\`\`cfg
\* a comment
CONSTANTS
  N = 3
  Procs = {p1, p2}
  None = None
  Limit <- DefaultLimit
SPECIFICATION Spec
INVARIANTS TypeOK Bound
PROPERTIES Grows Finishes
CHECK_DEADLOCK FALSE
\`\`\`

${table(
  ["Directive", "Argument", "Meaning"],
  [
    ["`SPECIFICATION`", "formula name", "The behaviour spec, usually `Init /\\ [][Next]_vars` plus fairness. Use this or `INIT` + `NEXT`."],
    ["`INIT`", "predicate name", "Initial-state predicate."],
    ["`NEXT`", "action name", "Next-state relation."],
    ["`INVARIANT`, `INVARIANTS`", "predicate names", "State predicates that must hold in every reachable state. Violation: exit code 12."],
    ["`PROPERTY`, `PROPERTIES`", "formula names", "Temporal formulas that must hold for every behaviour. Violation: exit code 13."],
    ["`CONSTANT`, `CONSTANTS`", "assignments", "Values for the module's `CONSTANT` parameters. An unassigned constant: exit code 151."],
    ["`CONSTRAINT`, `CONSTRAINTS`", "predicate names", "States that fail the predicate are not explored further."],
    ["`ACTION_CONSTRAINT`, `ACTION_CONSTRAINTS`", "action names", "Steps that fail the action formula are not taken."],
    ["`SYMMETRY`", "operator name", "A set of permutations, such as `Permutations(Procs)`, under which states are identified."],
    ["`VIEW`", "operator name", "States are identified by the value of this expression instead of by all variables."],
    ["`ALIAS`", "operator name", "A record expression printed in place of the variables in counterexample states."],
    ["`POSTCONDITION`, `POSTCONDITIONS`", "operator names", "Constant-level predicates evaluated once after the search. False: exit code 10."],
    ["`CHECK_DEADLOCK`", "`TRUE` or `FALSE`", "Whether a state with no successor is an error. Default `TRUE`. `-deadlock` on the command line sets it to `FALSE`."],
  ],
)}
`,
    },
    {
      heading: "Constant values in the configuration",
      body: md`
${table(
  ["Form", "Meaning", "Example"],
  [
    ["`C = 3`", "Integer.", "`N = 3`"],
    ["`C = \"text\"`", "String.", "`Mode = \"fast\"`"],
    ["`C = TRUE`", "Boolean.", "`Debug = FALSE`"],
    ["`C = {a, b}`", "Set. Bare identifiers are model values.", "`Procs = {p1, p2}`"],
    ["`C = C`", "A model value: equal only to itself.", "`None = None`"],
    ["`C <- Op`", "Replace C by the definition `Op` from the module.", "`Limit <- DefaultLimit`"],
  ],
)}

A model value is an uninterpreted constant. Two different model values are never equal, and a model value is not equal to any integer or string.
`,
    },
  ],
});
