import { FACTS, fmt } from "../../../facts.ts";
import { defineDoc, md } from "../support.ts";

const L = FACTS.limits;

const releaseList = FACTS.platforms.releases.map((release) => release.label).join(", ");

/**
 * What ttla does not do. Source: the README and the Zig source. Plain statements, one per
 * bullet. A number appears only where it is the limit itself, from
 * src/facts.ts. Benchmark numbers stay on the benchmarks article
 * (test/facts.test.ts fails on an Arena numeral here).
 */
export const limits = defineDoc({
  quadrant: "explanation",
  slug: "limits",
  title: "What ttla does not do",
  description:
    "Every known limit of ttla in one list: it checks a spec and not your code, only inside the limits you set, and some modes, platforms and builds do less.",
  directAnswer:
    "ttla checks a spec, not your code, and the search is complete only inside the limits you set. It does not check written proofs, and its proof modes cover part of TLA+. Liveness checking has a size cap, some platforms interpret specs where others compile them, and the browser build does less.",
  keywords: ["limits", "limitations", "liveness", "symbolic", "prove", "tlaps", "platforms", "wasm", "embedding", "tlc"],
  order: 4,
  relatedPaths: [
    "/docs/explanation/benchmarks",
    "/docs/explanation/por-and-symbolic",
    "/docs/guides/trace-conformance",
    "/docs/guides/migrate-from-tlc",
    "/docs/reference/wasm-api",
    "/docs/guides/embed-sdk",
  ],
  sections: [
    {
      heading: "It checks the spec, not your code",
      body: md`
- ttla runs a spec: a short file that lists the steps and the rules. It does not read your code.
- A bug that exists only in the code is invisible to it. To cover the code, check a log of the running system with \`--trace\`. [Check a real execution against a spec](/docs/guides/trace-conformance) shows how.
- A rule that is too weak passes. \`ttla mutate\` plants small bugs in the spec and reports which ones your rules miss.
- \`ttla Spec.tla\` does not translate PlusCal, a pseudocode notation that ttla translates to TLA+. Run \`ttla pcal\` first. The playground is the one place that translates before checking.
`,
    },
    {
      heading: "Complete only inside the limits you set",
      body: md`
- The search is complete only inside the limits you set, such as two nodes and three clock ticks. A pass with two nodes says nothing about five.
- The number of states grows quickly as the limits grow. A state is one snapshot of every variable in the spec.
- Like TLC, the Java model checker most TLA+ users run, ttla uses one worker unless you pass \`-workers\`. Pass \`-workers auto\` to use every core.
- \`-workers\` accepts up to 1024. A run uses at most ${L.generalWorkersMax} worker threads, and at most ${L.bitpackWorkersMax} on the \`bitpack\` tier.
- The \`-json\` result has no trace in it. Add \`-dumpTrace json FILE\` or \`--dump-itf FILE\` to get one.
`,
    },
    {
      heading: "Proofs and symbolic checking",
      body: md`
- ttla does not check written proofs. Proofs for TLAPS, the TLA+ proof system, are ignored. The \`TLAPS\` module is bundled only so that \`EXTENDS TLAPS\` resolves.
- \`--prove\` and \`--symbolic\` cover Booleans, integer arithmetic with addition and comparison, and records, tuples and functions of a fixed shape. A spec that multiplies two variables ends in a runtime error.
- A \`--symbolic\` run can exit 0 after checking a fixed depth only. Read its last line, or the JSON field \`symbolic_proved\`, to see whether it proved the rule.
- \`--prove\` exits 12 when its proof of an invariant (a rule that must hold in every state) fails. That includes a rule that is true and too weak to prove. It exits 255 when the solver cannot decide.
- \`--symbolic=ic3\` needs a separate solver that you install.
- Apalache, a symbolic checker for TLA+, covers a wider fragment than these modes.

[Partial-order reduction, symmetry and symbolic checking](/docs/explanation/por-and-symbolic) explains the fragment.
`,
    },
    {
      heading: "Liveness rules have a size cap",
      body: md`
- Rules that say something eventually happens (liveness rules) are checked on a graph capped at ${fmt.powerOfTwo(L.livenessProductNodes)} nodes. That graph pairs every reachable state with the states of a tableau built from the rule, so it can be much larger than the state graph.
- A run that reaches the cap stops with an error and gives no verdict.
- A check can also exhaust memory before it reaches the cap. The [issue tracker](${FACTS.repo.issuesUrl}) has the open report.
- \`--por\`, \`--auto-symmetry\` and \`--gpu\` do not apply to liveness rules. The first two fall back to the full search.
`,
    },
    {
      heading: "Platforms",
      body: md`
- Release builds exist for: ${releaseList}. There is no build for Windows on ARM64 or for BSD.
- Specs are compiled to machine code on ${fmt.jitPlatforms()}. On Windows and Intel Macs they are interpreted.
- The Linux builds are statically linked. The macOS builds link Apple's system frameworks.
- \`--gpu\` runs on Apple Silicon only.
- A run with \`--gpu\` can finish without a line that says which engine ran.
- The PowerShell installer installs the x86_64 Windows build only.
- \`npx tiger-tla\` covers the same operating systems and processors as the native release builds. It needs Node ${FACTS.sdk.nodeMin} or later and downloads the release archive on its first run.
- The GitHub Action's own default installs an older release. Set \`version\` in the step, as every snippet in these docs does.
`,
    },
    {
      heading: "The browser build",
      body: md`
- The browser build runs on one thread and interprets the spec.
- It has no \`bitpack\` tier, no disk store, no checkpoints, no \`--cache\`, no \`--prove\`, no \`--por\`, no \`-simulate\` and no \`--trace\`.
- It reads one module. A spec cannot extend a second file of your own.
- The npm package \`${FACTS.sdk.npmPackage}\` is a different module. It accepts several modules, and it has no language server and no PlusCal translator.

The [WASM API reference](/docs/reference/wasm-api) lists what the browser build exports.
`,
    },
    {
      heading: "Inside your own process",
      body: md`
- \`libtiger_tla\` and the WebAssembly SDK run in your process. A bug in the checker can abort that process. Run a spec you do not trust in a subprocess or a WebAssembly worker.
- A prepared model takes one call at a time. Prepare one model per thread to check in parallel.
- The default SDK build leaves out the JIT, worker threads and the GPU code.
- Bindings ship for ${fmt.sdkLanguages()}. Rust and Go have recipes through the C ABI and no shipped bindings.

[Embed ttla in a test or simulator](/docs/guides/embed-sdk) covers the limits and the cancellation it does offer.
`,
    },
    {
      heading: "TLC features it leaves out",
      body: md`
- No trace-explorer spec is generated (\`-generateSpecTE\`, \`-noTE\`).
- TLC's \`-debugger\` is not offered. ttla has its own, \`ttla debug\`.
- There is no \`-userFile\`.
- \`-postCondition\` is not a flag. Write \`POSTCONDITION\` in the \`.cfg\`.
- The \`java\` shim runs the main class \`tlc2.TLC\` and no other.
- An option ttla does not know stops the run with exit code 1.

[Migrate from Java TLC](/docs/guides/migrate-from-tlc) lists every option that differs.
`,
    },
    {
      heading: "Speed and agreement with TLC",
      body: md`
Every speed and agreement figure is on [Benchmarks and methodology](/docs/explanation/benchmarks#what-the-numbers-do-not-say), with what it measured, on which release, and where ttla was not the fastest.
`,
    },
    {
      heading: "A young project",
      body: md`
- The first release was on ${fmt.longDate(FACTS.firstReleaseDate)}.
- The project has ${fmt.word(FACTS.repo.maintainers)} maintainer.
- Command-line flags and the C ABI may still change between releases.
`,
    },
  ],
});
