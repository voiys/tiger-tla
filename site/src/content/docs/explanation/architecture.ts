import type { DocWithFigures } from "../../../pages/docs/articleFigures.ts";
import { FACTS, fmt } from "../../../facts.ts";
import { defineDoc, md, table } from "../support.ts";

const L = FACTS.limits;

/**
 * Sources: the README and the Zig source (src/pipeline.zig for the tier order, src/aot.zig for
 * the automatic x86_64 path). No timings here: they live in the benchmarks
 * article.
 */
const article = defineDoc({
  quadrant: "explanation",
  slug: "architecture",
  title: "How ttla is built, and why",
  description:
    "How ttla checks a spec: two state-storage tiers, bytecode that becomes machine code on some platforms, fingerprints, liveness and the WebAssembly build.",
  directAnswer: `ttla is one Zig program with no third-party build dependencies. It checks a spec on one of two tiers: \`bitpack\` packs each state into a fixed-width row of bits, and \`general\` runs bytecode for everything else, compiled to machine code on ${fmt.jitPlatforms()}. The same source compiles to a WebAssembly module with no imports.`,
  keywords: ["architecture", "tigerstyle", "bitpack", "general tier", "jit", "x86_64", "arm64", "wasm", "zig", "design", "fingerprint"],
  order: 1,
  relatedPaths: [
    "/docs/explanation/benchmarks",
    "/docs/explanation/por-and-symbolic",
    "/docs/explanation/limits",
    "/docs/reference/wasm-api",
    "/docs/reference/cli",
  ],
  sections: [
    {
      heading: "The problem being solved",
      body: md`
ttla is a model checker: a program that runs a spec through every state it can reach. A spec is a short file that lists the steps and the rules. A state is one snapshot of every variable in it.

The work is one search loop. Take a state, compute every state one step away, and ask of each whether it has been seen before. A check runs that loop once for every state it reaches, so the cost of one pass decides the cost of the check. Parsing and reporting are a small part.

TLC, the Java model checker most TLA+ users run, walks the spec's syntax tree on the JVM and stores each TLA+ value as a heap object. Each new state costs allocations and garbage collection, and each run starts a JVM first.

ttla keeps TLC's semantics, command line, output format and exit codes. It changes how the loop runs. The rest of this page describes how. The measured result is in [Benchmarks and methodology](/docs/explanation/benchmarks).
`,
    },
    {
      heading: "One pipeline, two tiers",
      body: md`
Every check goes through the same stages:

1. Load the module and the modules it extends.
2. Parse the \`.cfg\`.
3. Evaluate the constants and compile the steps.
4. Run the search. It checks each invariant, a rule that must hold in every state, as states are found.
5. If the \`.cfg\` has liveness rules (rules that say something eventually happens), check them on the recorded state graph.

Stage 4 has two implementations, called tiers.

${table(
  ["What differs", "`bitpack` tier", "`general` tier"],
  [
    ["A state is", "a fixed-width row of bits", "a row of 32-bit value identifiers"],
    ["Applies to", "specs whose variables range over finite domains known up front", "any spec TLC can check"],
    ["Runs as", "operations on packed words", "bytecode, or machine code where a JIT exists"],
    ["Workers", `up to ${L.bitpackWorkersMax}`, `up to ${L.generalWorkersMax}`],
    ["Reports", "passing checks only", "every result, including traces"],
  ],
)}

A mutual-exclusion protocol over five processes has a few dozen bits of state. Packed into machine words, one step is a few shifts and masks, and the set of visited states is a table of integers. A spec that builds sequences of records of sets has no fixed shape to pack. It needs a real value representation.

With \`--tier auto\`, the default, the search picks a tier in this order:

1. The \`bitpack\` tier tries the spec. It declines when it cannot represent some part of it. It also declines when it finds a violation.
2. On x86_64 Linux, ttla next tries to compile the spec's bit-packed form straight to machine code. This path skips specs with liveness rules and declines on a violation.
3. The \`general\` tier runs. It handles every spec and produces every trace.

So one code path writes all traces and error text. That is the part that must match TLC character for character.

\`--tier compare\` runs both tiers and fails if they disagree. Two implementations of the same semantics check each other.

One more engine runs only when you ask for it:

- \`--gpu\` runs the search on an Apple Silicon GPU through Metal. It does no liveness checking, and it falls back to the CPU for a spec it cannot run.
`,
    },
    {
      heading: "The general tier: bytecode, then machine code",
      body: md`
The general tier does not walk the syntax tree while it searches. When the spec is loaded, each step and each invariant is compiled once into flat bytecode. The compiler also records which variables each step reads and writes.

Those read and write sets are used twice. They feed an index of guards, so the search skips steps that cannot be enabled. And partial-order reduction uses them to decide that two steps are independent.

Some constructs stay off the bytecode path: \`CHOOSE\`, \`ENABLED\`, higher-order operators, recursive definitions and lazily evaluated functions. An expression that uses one is handed to the full evaluator, which implements all of TLA+. No spec is rejected for it. That expression runs slower.

On some targets the bytecode is compiled again, to machine code, inside the process:

${table(
  ["Target", "How the general tier runs"],
  [
    ["x86_64 Linux", "machine code (JIT)"],
    ["ARM64 macOS and Linux", "machine code (JIT)"],
    ["Windows, Intel macOS", "bytecode"],
    ["WebAssembly", "bytecode"],
  ],
)}

The JIT is written in Zig and emits machine code directly. It uses no LLVM and no assembler, so there is no compiler to load at start-up. That matters when the checker runs on small specs in a test loop.
`,
    },
    {
      heading: "How states are stored",
      body: md`
Values in the general tier live in two append-only arenas. The first holds everything built while one state is expanded. It is reset as a whole afterwards, so evaluation never frees a single value. The second is permanent and stores each distinct value once. States that share an unchanged variable share its storage.

After the initial states are computed, ttla infers a fixed shape for each variable where one exists: a scalar, a function over a fixed domain, a record or a tuple. It then flattens each state into a row of 32-bit identifiers. If a later state breaks the inferred shape, ttla falls back to the unflattened representation.

The set of visited states does not hold states. It holds a 128-bit hash of each state, called its fingerprint. That bounds memory, and it makes a collision possible: two different states with one fingerprint. The second would be skipped. Two things address that:

- Every passing run prints the collision estimate TLC prints. It uses TLC's formula for 64-bit fingerprints, so it overstates the risk for 128 bits.
- \`--exact-keys\` compares full states on every fingerprint match. It uses more memory.

When the queue of unexplored states does not fit in RAM, \`-store\` moves it to disk in checksummed chunks. A chunk that was corrupted on disk fails its checksum and does not turn into a wrong verdict. [Check large state spaces](/docs/guides/large-state-spaces) has the commands.
`,
    },
    {
      heading: "Liveness on the recorded graph",
      body: md`
An invariant is checked on each state as it is found. A liveness rule cannot be. "Eventually" is a statement about runs that never end, so the checker needs the whole graph of reachable states first.

ttla records that graph in compressed sparse row form. It negates the rule and turns it into a small automaton called a tableau. It then searches the product of the graph and the tableau for a cycle that satisfies the fairness assumptions and breaks the rule. A violation is reported as a lasso: the shortest path to the cycle, then the cycle.

The product is capped at ${fmt.powerOfTwo(L.livenessProductNodes)} nodes. A run that reaches the cap stops with an error and gives no verdict.

The liveness code reads the state graph through one interface, so the same code serves both tiers. On the \`bitpack\` tier it evaluates the rule against packed rows and decodes only the states of the trace it reports.
`,
    },
    {
      heading: "TigerStyle",
      body: md`
The Zig code follows a set of rules called TigerStyle. Each one has a reason that matters to a checker.

${table(
  ["Rule", "Reason"],
  [
    ["At least two meaningful assertions per function", "A logic bug trips an assertion near its cause. Without one it can surface far away, as a wrong verdict."],
    ["Assertions stay on in release builds", "Releases are built in ReleaseSafe mode. A crash can be reported and fixed. A wrong \"no error found\" goes unnoticed."],
    ["No runtime recursion", "Every tree or graph walk uses an explicit, bounded stack. A deeply nested spec cannot overflow the call stack. WebAssembly has a small, fixed stack."],
    ["Functions of at most 70 lines, lines of at most 100 columns", "A function that fits on a screen can be checked by reading it."],
    ["No memory leaks", "Tests run under a leak-detecting allocator. A check can run for hours."],
    ["No third-party build dependencies", "The build needs the Zig compiler and nothing else. The source also compiles to a freestanding target."],
    ["No special cases keyed on spec names", "Behavior must follow from TLC's semantics. A fast path that recognized a benchmark spec would make the benchmark meaningless."],
  ],
)}

"No dependencies" is about the build. At run time, \`--symbolic=ic3\` calls a solver you install, and the macOS binary links Apple's system frameworks.
`,
    },
    {
      heading: "The WebAssembly build",
      body: md`
The browser playground runs the same checker, compiled for \`wasm32-freestanding\`. The module has ${FACTS.wasm.imports} imports. It asks the host for no clock, no file and no random number, and reads only the text it is given.

A browser sandbox takes some things away:

- No threads, so one worker.
- No file system, so no disk store, no checkpoints, no cache, and no modules of your own in other files.
- No executable memory, so no JIT. The bytecode runs as bytecode.
- No \`bitpack\` tier. This build leaves it out, and \`auto\` resolves to the general tier.

The language server and the PlusCal translator are compiled into the same module. PlusCal is a pseudocode notation that ttla translates to TLA+. That is why the playground editor has diagnostics and hover without a server behind it.

The npm package \`${FACTS.sdk.npmPackage}\` is a second, smaller module. It accepts specs made of several modules and has no language server. The [WASM API reference](/docs/reference/wasm-api) documents the playground module.
`,
    },
    {
      heading: "How correctness is argued",
      body: md`
A checker that returns a wrong "no error found" does harm, so the evidence comes from several directions:

- **Differential testing.** ttla runs in FuzzTLA, the TLA+ Foundation's test harness for model checkers, which files a finding when a checker and TLC disagree. Every finding it filed against ttla is closed. The counts and versions are in [Benchmarks and methodology](/docs/explanation/benchmarks#differential-testing-with-fuzztla).
- **An independent conformance run.** The TLA+ Arena compares ttla with TLC on generated modules. Its counts, including the modules ttla crashed on, are in [Benchmarks and methodology](/docs/explanation/benchmarks#independent-tla-arena-run).
- **Two tiers.** \`--tier compare\` checks them against each other.
- **Replay.** A trace found with \`--symbolic\` or \`--auto-symmetry\` is replayed through the plain evaluator before it is reported.

None of this is a proof that ttla is correct. [What ttla does not do](/docs/explanation/limits) lists the known gaps.

Version ${FACTS.version} is built with Zig ${FACTS.zig} and released under the ${FACTS.license} license.
`,
    },
  ],
});

/**
 * Fig 1, the filing cabinet (src/figures/checker): the breadth-first search and the set of states
 * already seen, drawn on the late-save spec. It follows the paragraph that describes that loop.
 */
export const architecture: DocWithFigures = {
  ...article,
  figures: [
    {
      section: "The problem being solved",
      afterParagraph: "The work is one search loop.",
      before: [
        {
          kind: "text",
          markdown:
            "The drawing shows that search on a small spec: two servers take turns saving with a numbered ticket, and a slow save can land after a newer one. Call it the late save. Each card is one state.",
        },
      ],
      figure: "checker",
      fig: "Fig 1",
    },
  ],
};
