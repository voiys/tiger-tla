import { defineDoc, md, table } from "../support.ts";

export const porAndSymbolic = defineDoc({
  quadrant: "explanation",
  slug: "por-and-symbolic",
  title: "Partial-order reduction, symmetry and symbolic checking",
  description:
    "Why tiger-tla's opt-in reductions are sound: certified partial-order reduction, automatic symmetry, symbolic BMC with k-induction, and --prove CTI triage.",
  directAnswer:
    "tiger-tla has four opt-in ways to do less work than visiting every state. `--por` skips interleavings of independent actions, `--auto-symmetry` stores one state per group of equivalent states, `--symbolic` reasons about integers and Booleans with a solver, and `--prove` checks that an invariant is inductive. Each either proves it applies or falls back and says so.",
  keywords: ["partial-order reduction", "por", "ample set", "symmetry", "symbolic", "bmc", "k-induction", "qf_lia", "smt", "inductive invariant", "cti"],
  order: 3,
  relatedPaths: ["/docs/guides/large-state-spaces", "/docs/explanation/architecture", "/docs/reference/cli", "/docs/explanation/benchmarks"],
  sections: [
    {
      heading: "Why states explode, and three different reasons",
      body: md`
An explicit-state checker visits every reachable state. The number of states grows multiplicatively with almost everything, and it helps to separate three sources of growth, because each has a different remedy.

${table(
  ["Source", "Example", "Growth", "Remedy"],
  [
    ["Interleaving", "Three processes each take three local steps", "Every ordering of independent steps is a different path through different states", "Partial-order reduction"],
    ["Symmetry", "Eight interchangeable nodes", "Every renaming of the nodes is a different state", "Symmetry reduction"],
    ["Data", "A balance between 1 and 1,000,000,000", "One state per value", "Symbolic checking"],
  ],
)}

All three remedies share one obligation. A reduction that skips a state containing a bug turns "no error found" into a false statement, and nothing in the output would show it. So the design rule in tiger-tla is the same for each: a reduction is applied only when the checker can establish, from the spec itself, that the reduced search finds a violation whenever the full search would. Otherwise it runs the full search and prints the reason.

That is why all of them are opt-in, and why each prints a line saying whether it was active.
`,
    },
    {
      heading: "Partial-order reduction: Mode A and Mode B",
      body: md`
Take three counters, each incremented by its own action up to 3, with an invariant that mentions only the first. The full search visits all 4 × 4 × 4 = 64 combinations. But the order in which independent counters tick cannot matter to an invariant that only looks at one of them. Exploring one representative ordering is enough.

tiger-tla calls the full search Mode A and the reduced one Mode B. Mode B works on a static dependence graph: two actions are connected when one writes a variable the other reads or writes. The connected components of that graph are groups of actions that cannot affect anything outside the group. At a given state, the search may expand only one component, an ample set, instead of all enabled actions, if four conditions hold:

${table(
  ["Condition", "Requirement", "What goes wrong without it"],
  [
    ["C0", "The component has at least one enabled action in this state.", "Expanding nothing would invent a deadlock."],
    ["C1", "The component is a complete connected component of the dependence graph.", "An outside action could enable, disable or fail to commute with one inside, so skipped orderings could reach different states."],
    ["C2", "No action in the component writes a variable that any invariant reads.", "A skipped ordering could pass through a state where the invariant is false."],
    ["C3", "Every successor produced is new: none is among the states already visited up to the current depth.", "The search could postpone the other components forever around a cycle and never explore them."],
  ],
)}

C1 and C2 are decided before the search from the read and write sets the bytecode compiler already computed. C0 and C3 are checked at each state while searching. On the three-counter model this reduces 64 distinct states to 10:

\`\`\`text
Mode B (--por): active (3 components, 2 invisible, 6 ample commits).
\`\`\`

The word "certified" in the option's description refers to this: Mode B is entered only when the static conditions are established for the model at hand. Anything the analysis cannot see through makes it decline: temporal properties, \`SYMMETRY\`, \`VIEW\`, state or action constraints, \`ENABLED\` inside an action or invariant, or actions that all share variables. Then the run is Mode A, with a line such as

\`\`\`text
Mode B (--por): falling back to Mode A (all action components are visible to invariants).
\`\`\`

Two consequences are worth knowing. The reduction preserves invariants and deadlocks, not liveness, which is why temporal properties force a fallback. And it rewards specs written the way distributed systems actually are: processes with mostly private state and a small shared interface. A spec in which every action touches one global record has a single component and nothing to reduce.
`,
    },
    {
      heading: "Symmetry, detected automatically",
      body: md`
If a spec treats the nodes \`n1\` to \`n8\` identically, then a state where \`n1\` voted yes and the rest are idle is, for every property the spec can express, the same as the state where \`n5\` did. The reachable states fall into groups, called orbits, whose members differ only by renaming. Checking one member of each orbit is enough.

In a model where each of eight nodes is idle or has voted yes or no, the full search finds 3^8 = 6,561 states. Up to renaming, a state is described by how many nodes are in each of the three conditions, and there are 45 ways to split eight nodes three ways:

\`\`\`text
Auto-symmetry (--auto-symmetry): active (1 block(s), 8 model values).
286 states generated, 45 distinct states found, 0 states left on queue.
\`\`\`

Java TLC supports this through a \`SYMMETRY\` entry in the configuration, and leaves the proof that the set really is symmetric to the user. Declaring symmetry for a set the spec does not treat symmetrically silently hides states.

\`--auto-symmetry\` removes that risk by doing the proof. It looks for constants that are sets of model values and inspects every use of them in the spec. A set qualifies only if nothing distinguishes its elements: no ordering, no arithmetic, no indexing into sequences by them, no \`CHOOSE\` over them, no element named individually. If any use fails, that set is left alone.

Two further safeguards sit behind the static check. Every counterexample found in the reduced search is replayed against the unreduced semantics before it is reported, so a trace is always a real behaviour of the spec as written. And if that replay ever disagrees, the run is repeated without reduction.

Symmetry reduction preserves safety properties. With liveness or fairness in the configuration it falls back, as it does alongside \`--por\`, checkpoints and a hand-written \`SYMMETRY\`.
`,
    },
    {
      heading: "Symbolic checking: BMC and k-induction",
      body: md`
Some models are large for a reason no reduction of the explicit search can fix. A transfer between two accounts whose balances sum to a billion has around a billion states that all behave alike. Enumerating them proves little that algebra would not prove at once.

\`--symbolic\` does not enumerate. It translates \`Init\`, \`Next\` and the invariants into formulas over integer and Boolean unknowns and hands questions about them to a solver. Two questions are asked, at increasing depth k.

**Bounded model checking** asks: is there a sequence of k steps from an initial state to a state that violates the invariant? A yes comes with concrete values, which are replayed through the ordinary evaluator and reported as a normal counterexample:

\`\`\`text
Symbolic mode (--symbolic): counterexample found and verified via BMC at k=3.
\`\`\`

**k-induction** asks the converse, and is what turns testing into proof: can k consecutive states that all satisfy the invariant, and are all different, be followed by one that does not? If no such sequence exists and no violation was found within k steps, the invariant holds at every depth:

\`\`\`text
Symbolic mode (--symbolic): Proved safe for all depths via k-induction (k=0).
\`\`\`

That run proves the billion-state bank model without generating a state.

The solver is part of the binary. It decides linear integer arithmetic with Booleans (the SMT-LIB logic QF_LIA) using conflict-driven clause learning with a simplex-based arithmetic procedure. Integer ranges of any size, \`Nat\` and \`Int\` are handled as bounds, never enumerated. Records, tuples and functions over finite domains are flattened into scalars.

The limits follow from that. Non-linear arithmetic, such as the product of two variables, is outside the fragment, and so are data structures without a fixed shape. When the translation meets something it cannot express, the run ends with a runtime error instead of a verdict. It never answers "no error" for a spec it could not fully encode.

### A bounded result is not a proof

k-induction can fail to conclude even when the invariant is true. Consider a counter that starts at 0 and adds 2, with the invariant \`x # 5\`. No reachable state violates it. But the induction step asks about any state satisfying the invariant, and \`x = 3\` does: it is followed by \`x = 5\`. The state 3 is unreachable, and the invariant alone does not say so.

In that case the run stops at the depth limit and says exactly what it established:

\`\`\`text
Symbolic mode (--symbolic): Proved bounded-safe up to k=32; unbounded proof open.
\`\`\`

The exit code is 0, because no violation exists within 32 steps. The JSON field \`symbolic_proved\` is \`false\`. Treating that result as a full proof would be a mistake, and the wording and the field exist so that a script does not have to.
`,
    },
    {
      heading: "Inductive invariants and CTI triage",
      body: md`
\`--prove\` asks the induction question directly, for exactly one step, and then explains the answer. An invariant is inductive when two things hold:

- **Initiation:** every initial state satisfies it (\`Init => Inv\`).
- **Consecution:** every step from a state satisfying it leads to a state satisfying it (\`Inv /\ Next => Inv'\`).

An inductive invariant holds in every reachable state by induction on the length of the behaviour, with no bound and no enumeration. Most invariants people write first are true and not inductive: they describe the reachable states without excluding the unreachable ones that could step into trouble.

When consecution fails, the solver produces a counterexample to induction, a CTI: a state that satisfies the invariant and a step from it to one that does not. For the counter above:

\`\`\`text
Inductive Proof (--prove): UNREACHABLE CTI
CTI Pre-State (s0):
x = 3
CTI Post-State (s1) via <Next>:
x = 5
Triage: UNREACHABLE within depth 8; strengthen invariant to exclude s0.
\`\`\`

A CTI by itself is ambiguous. It is either a real bug, if the pre-state can be reached, or a sign that the invariant is too weak, if it cannot. Telling these apart by hand is the tedious part of inductive proofs, so \`--prove\` does it: it searches from \`Init\` for the pre-state, up to \`--triage-depth\` steps.

${table(
  ["Outcome", "Meaning", "What it tells you"],
  [
    ["`proved`", "Initiation and consecution both hold.", "The invariant holds in every reachable state, for all time."],
    ["`init_violated`", "Some initial state violates the invariant.", "The invariant or `Init` is wrong."],
    ["`reachable_bug`", "The CTI pre-state is reachable from `Init`.", "A real violation; the trace to it is printed."],
    ["`unreachable_strengthen_inv`", "The pre-state was not reached within the triage depth.", "The invariant is probably true but not inductive. Exclude the pre-state."],
    ["`unknown`", "The solver could not decide.", "Nothing is established."],
  ],
)}

For the counter, the CTI points at the missing fact: reachable values are even. Adding that to the invariant, \`x % 2 = 0 /\ x # 5\`, makes it inductive, and the same command reports \`PROVED\`.

The loop of proposing an invariant, reading the CTI and strengthening is how inductive proofs are found in practice. Triage shortens each turn of it by answering the first question a person would ask about every CTI.
`,
    },
    {
      heading: "How the four relate",
      body: md`
${table(
  ["", "`--por`", "`--auto-symmetry`", "`--symbolic`", "`--prove`"],
  [
    ["Still an explicit search", "yes", "yes", "no", "no"],
    ["Attacks", "interleaving", "renaming", "data ranges", "unbounded depth"],
    ["Checks", "invariants, deadlock", "invariants, deadlock", "invariants, deadlock", "invariants"],
    ["Spec restrictions", "none; falls back", "none; falls back", "integers, Booleans, finite structures", "same as `--symbolic`"],
    ["When it cannot apply", "full search, with a reason", "full search, with a reason", "runtime error", "`unknown`"],
    ["A positive answer means", "same as the full search", "same as the full search", "proof, or bounded-safe up to k", "proof for all depths"],
  ],
)}

The two explicit reductions are conservative accelerations: they return the full search's verdict or become the full search. The two symbolic modes answer a different question, are restricted to a fragment of TLA+, and are strict about saying when they have not answered it.

None of them is on by default. The default check behaves as Java TLC does, state for state, because that equivalence is what the rest of the tool's correctness argument is built on. The reductions are for when the default has told you the model is too big, and each is designed so that turning it on cannot cost you a bug.
`,
    },
  ],
});
