import { FACTS } from "../facts.ts";
import { defineDoc, md, table } from "../support.ts";

export const architecture = defineDoc({
  quadrant: "explanation",
  slug: "architecture",
  title: "How tiger-tla is built, and why",
  description:
    "Why tiger-tla has two state-storage tiers, a bytecode VM with native x86_64 and ARM64 JITs, TigerStyle coding rules, and a zero-import WebAssembly build.",
  directAnswer:
    "tiger-tla is one Zig program with no external dependencies. It checks a spec on one of two tiers: `bitpack` packs finite-domain states into fixed-width bit rows, and `general` runs a bytecode VM, compiled to native code on x86_64 and ARM64, for everything else. The same source compiles to a WebAssembly module with zero imports.",
  keywords: ["architecture", "tigerstyle", "bitpack", "general tier", "jit", "x86_64", "arm64", "wasm", "zig", "design", "fingerprint"],
  order: 1,
  relatedPaths: ["/docs/explanation/benchmarks", "/docs/explanation/por-and-symbolic", "/docs/reference/wasm-api", "/docs/reference/cli"],
  sections: [
    {
      heading: "The problem being solved",
      body: md`
An explicit-state model checker does one thing a very large number of times: take a state, compute every successor, and ask whether each one has been seen before. For a model with a hundred million transitions, the cost of one iteration of that loop is the whole story. Parsing, configuration handling and reporting are noise by comparison.

Java TLC, the reference checker, interprets the spec's syntax tree on the JVM and represents every TLA+ value as a heap object. That is general and it is correct, but each successor costs allocations, pointer chasing and garbage collection, and each run pays JVM start-up before the first state.

tiger-tla keeps TLC's semantics, command line, output and exit codes, and changes how the inner loop is executed. Most of its design follows from one question: how little work can one successor cost, without ever returning a different answer from TLC?
`,
    },
    {
      heading: "One pipeline, two tiers",
      body: md`
Every check goes through the same stages: load the module and what it extends, parse the \`.cfg\`, build the model environment, run the safety search, and, when the configuration has temporal properties, run the liveness check on the recorded state graph.

The safety search is where the two tiers differ.

${table(
  ["", "`bitpack` tier", "`general` tier"],
  [
    ["State representation", "A fixed-width row of bits", "A row of interned value identifiers"],
    ["Applies to", "Models whose variables range over finite domains known up front", "Any model TLC can check"],
    ["Execution", "Operations on packed words", "Bytecode VM, native code where a JIT exists"],
    ["Workers", "up to 8", "up to 16"],
    ["Reports", "Successful checks only", "Everything, including counterexamples"],
  ],
)}

The split exists because the two kinds of model want opposite things. A mutual-exclusion protocol over five processes has a few dozen bits of state; packing it into machine words makes a successor a handful of shifts and masks, and the visited set a table of integers. A spec that builds sequences of records of sets has no fixed shape to pack, and needs a real value representation.

With \`--tier auto\`, the default, the bitpack tier looks at the model first. If it cannot represent some part of it, it declines and the general tier runs. It also declines when it finds a violation: the general tier then reruns the model and produces the counterexample. That keeps exactly one code path responsible for traces and error text, which is the part that has to match TLC character for character.

\`--tier compare\` runs both tiers and fails if they disagree. It exists because two independent implementations of the same semantics are a cheap and strong test of each other.
`,
    },
    {
      heading: "The general tier: bytecode, then machine code",
      body: md`
The general tier does not walk the syntax tree while checking. When the model is loaded, every action and invariant is compiled once into a flat slot-based bytecode, together with a static analysis of which variables each action reads and writes.

That analysis pays for itself more than once. It feeds an index of action guards, so the search does not evaluate actions that cannot be enabled, and it is what partial-order reduction uses to decide that two actions are independent.

Some constructs are deliberately left out of the fast path: \`CHOOSE\`, \`ENABLED\`, higher-order operators, recursive definitions and lazily evaluated functions. When the compiler meets one, that expression is handed to the full evaluator, which implements all of TLA+. Nothing is rejected; it runs on the slower path.

On two processor families the bytecode is compiled again, to machine code, inside the process:

${table(
  ["Target", "General-tier execution"],
  [
    ["x86_64 Linux", "native JIT"],
    ["ARM64 macOS and Linux", "native JIT"],
    ["Other native targets, such as Windows", "bytecode VM"],
    ["WebAssembly", "bytecode VM"],
  ],
)}

The JIT is written in Zig like everything else and emits code directly, with no LLVM and no assembler dependency. That choice is about start-up time as much as purity: a model checker is often run on small models in a test loop, and a compiler that takes a second to warm up would cost more than it saves.
`,
    },
    {
      heading: "How states are stored",
      body: md`
Values in the general tier live in two append-only arenas. One holds everything built while a single state is being expanded and is reset as a whole afterwards, so evaluation never frees individual values. The other is permanent and hash-consed: a value copied into it is stored once, and states that share an unchanged variable share its storage.

After the initial states are computed, the checker infers a fixed shape for each variable where one exists (a scalar, a function over a fixed domain, a record, a tuple) and flattens the state into a compact row of 32-bit identifiers. Fingerprints are computed directly over that row. If a later state breaks the inferred shape, the checker falls back to the unflattened representation rather than guess.

The visited set stores fingerprints, not states, which is what bounds memory. That makes a collision theoretically possible, so every successful run prints the same collision-probability estimate TLC prints, and \`--exact-keys\` trades memory for a full state comparison on every fingerprint hit.

When even fingerprints and the frontier do not fit, \`-store\` moves the frontier to disk in checksummed chunks. The checksums are there because a long run on a large disk is exactly where silent corruption would otherwise turn into a wrong verdict.
`,
    },
    {
      heading: "Liveness on the recorded graph",
      body: md`
Safety properties are checked while states are generated. Temporal properties cannot be: "eventually" is a statement about infinite behaviours, so the checker needs the whole reachable graph.

tiger-tla records the graph in compressed sparse row form, negates the property, and normalises it into a set of possible error models plus a tableau. It then searches the product of graph and tableau for a strongly connected component that satisfies the fairness assumptions and violates the property. A violation is reported as a lasso: a shortest path to the cycle, then the cycle.

The liveness code talks to the state graph through a small interface, so the same implementation serves both tiers. On the bitpack tier it evaluates the property's atoms against packed rows without decoding states, and decodes only the counterexample.
`,
    },
    {
      heading: "TigerStyle",
      body: md`
All of the Zig code follows a set of rules called TigerStyle. They are stricter than most projects accept, and each one is there for a reason that matters to a verification tool.

${table(
  ["Rule", "Why it is worth the cost here"],
  [
    ["At least two meaningful assertions per function", "The checker states its own invariants in code. A logic bug tends to trip an assertion near its cause instead of surfacing as a wrong verdict far away."],
    ["Assertions stay on in release builds", "Releases are built in ReleaseSafe mode. A crash is recoverable; a silently wrong \"no error found\" is not."],
    ["No runtime recursion", "Every tree or graph walk uses an explicit, bounded stack. Deeply nested specs cannot overflow the call stack, which matters most in WebAssembly, where the stack is small and fixed."],
    ["Functions of at most 70 lines, lines of at most 100 columns", "A function that fits on a screen can be checked by reading it."],
    ["No memory leaks", "Tests run under a leak-detecting allocator. A checker that runs for hours cannot afford slow growth."],
    ["No external dependencies", "The build needs only the Zig compiler. There is nothing to audit but this repository, and nothing that prevents compiling to a freestanding target."],
    ["No special cases keyed on spec names", "Behaviour must follow from TLC's semantics in general. A fast path that recognised a benchmark would be worthless as evidence."],
  ],
)}

The rules interact. Zero dependencies and zero recursion together are what make the WebAssembly build possible at all; assertion density is what makes it reasonable to trust a hand-written JIT.
`,
    },
    {
      heading: "The WebAssembly build",
      body: md`
The browser playground does not talk to a server. It runs the same checker, compiled for \`wasm32-freestanding\`, with an import list that is empty: the module asks the host for nothing, not a clock, not a file, not a random number.

That is a direct consequence of the design above, and it was also a goal. A module with no imports cannot read or send anything, so running someone's spec in a browser tab has no access to anything but the text it was given. It can be cached forever, and it behaves identically everywhere.

What it leaves out is what a browser sandbox cannot offer or does not need:

- Threads, so one worker.
- A file system, so no disk store, checkpoints, cache or multi-file modules.
- Executable memory, so no JIT: the bytecode VM runs instead.
- The bitpack tier, which this build does not include; \`auto\` resolves to the general tier.

The language server and the PlusCal translator are compiled into the same module, which is why the playground editor has diagnostics and hover without a backend.
`,
    },
    {
      heading: "How correctness is argued",
      body: md`
A fast checker that is occasionally wrong is worse than no checker, so the project leans on several independent lines of evidence instead of one:

- The TLA+ Foundation validation suites and Java TLC's own test suite, run against tiger-tla.
- Differential fuzzing: generated specs are checked by both tiger-tla and Java TLC, and any difference in verdict or state count is a bug.
- The two tiers cross-checking each other through \`--tier compare\`.
- Every counterexample found by a reduction or by the symbolic backend is replayed through the plain evaluator before it is reported.
- Benchmarks count only when the distinct-state count and verdict match Java TLC, as described in [Benchmarks and methodology](/docs/explanation/benchmarks).

Version ${FACTS.version} is built with Zig ${FACTS.zig} and released under the ${FACTS.license} license.
`,
    },
  ],
});
