import { FACTS } from "../facts.ts";
import { defineDoc, md, table } from "../support.ts";

const B = FACTS.bench;

/**
 * Numbers are copied from bench/PROGRESSION.md, run `v0.9.0-wave23`
 * (2026-12-08T10:54:56Z), raw artifact
 * bench/runs/2026-12-08_105456_v0.9.0-wave23.json. The Wave 24 figures come
 * from the subject line of commit c26b466 and are labelled as such.
 */
export const benchmarks = defineDoc({
  quadrant: "explanation",
  slug: "benchmarks",
  title: "Benchmarks and methodology",
  description:
    "What the tiger-tla benchmark numbers measure, how same-machine runs are set up, the recorded v0.9.0 leaderboard, the Wave 24 follow-up, and what they leave out.",
  directAnswer:
    `On an ${B.host}, tiger-tla ${FACTS.version} checks 12 models from tlaplus/Examples in ${B.suite2} using ${B.suite2Ram} of peak memory, against ${B.warpspecWarm} for warm, ahead-of-time-cached warpspec. Wave 24 then cut that suite by 18.3%, to about ${B.wave24Suite2}, and reached a ${B.wave24M4Max} speedup on an Apple M4 Max.`,
  keywords: ["benchmarks", "performance", "methodology", "amd epyc", "m4 max", "warpspec", "java tlc", "peak memory", "speedup", "tlaplus/Examples"],
  order: 2,
  relatedPaths: ["/docs/explanation/architecture", "/docs/explanation/por-and-symbolic", "/docs/guides/large-state-spaces", "/docs/guides/migrate-from-tlc"],
  sections: [
    {
      heading: "What is being measured",
      body: md`
A benchmark number for a model checker answers a narrow question: how long does this binary take, start to finish, to exhaustively check this model with this configuration on this machine? Everything outside that sentence is not in the number.

Two suites are used, because one would mislead in either direction.

${table(
  ["Suite", "Models", "What it stresses"],
  [
    ["Quick suite", "5 small exhaustive models", "Start-up, parsing and the cost of a tiny run. Dominated by fixed overhead."],
    ["`tlaplus/Examples` suite", "12 models from the public TLA+ examples repository", "The inner loop: successor generation, the visited set, liveness. Dominated by throughput."],
  ],
)}

The quick suite is what a developer feels when running a small spec in a test loop. The examples suite is what a CI job feels on a real protocol. A checker can lead one and trail the other: \`fasttlc\` is fastest on the quick suite at 61.5 ms and takes 29.35 s on the examples.

The twelve examples are \`MCLamportMutex\`, \`Barriers\`, \`MCVoting\`, \`MCBinarySearch\`, \`MCDisruptor_MPMC\`, \`PaxosCommit\`, \`EWD998Small\`, \`MCbtree\`, \`FastPaxos\`, \`SpanTree\`, \`cf1s_folklore\` and \`TLCSailfish1\`. They come from the public repository maintained by the TLA+ community, not from this project.
`,
    },
    {
      heading: "How a run is set up",
      body: md`
${table(
  ["Parameter", "Value"],
  [
    ["Machine", "A fresh 8-vCPU AMD EPYC Linux VM with 16 GB RAM (15,991 MiB), Linux 6.8, created for the run and deleted afterwards"],
    ["Workers", "8 for every checker"],
    ["Timing", "Wall-clock time of the whole process, median of 3 runs, with the checkers interleaved"],
    ["Memory", "Peak resident set size of the process, from `/usr/bin/time`"],
    ["Inputs", "The same `.tla` and `.cfg` files for every checker"],
    ["Pass criterion", "Distinct-state count and verdict equal to Java TLC v1.8.0"],
  ],
)}

Three of these choices carry most of the weight.

**Same machine, same run.** Cloud VMs of one type are not equally fast. The log shows it directly: \`tla-next\`, timed alongside as an anchor in every run, ranged from 10.9 s to 20.9 s on the examples suite across fifteen runs. A number from one VM cannot be compared with a number from another, so every checker in a leaderboard is timed on the same VM in the same session.

**Interleaved medians.** Running checker A three times and then checker B three times lets a noisy neighbour penalise one of them. Interleaving spreads the noise, and the median discards the worst of it.

**A result that does not match TLC does not count.** Speed is only interesting for correct answers. A checker that reports a different number of distinct states has explored a different state space, and its time is the time for some other problem. Checkers that failed a model are shown with their pass count and are not ranked on total time.
`,
    },
    {
      heading: "The recorded leaderboard",
      body: md`
Run \`v0.9.0-wave23\`, recorded 2026-12-08. Examples suite, 12 models, 8 workers:

${table(
  ["Checker", "Mode", "Passed", "Total", "Geomean vs Java TLC", "Peak memory"],
  [
    ["warpspec (warm)", "ahead-of-time cache", "12/12", "4,147.2 ms", "53.0×", "349.1 MB"],
    ["**tiger-tla**", "immediate", "12/12", `**${B.suite2Ms}**`, `${B.geomeanVsTlc}`, "227.0 MB"],
    ["tlx", "immediate", "12/12", "7,393.5 ms", "15.7×", "669.0 MB"],
    ["tla-next v0.5.0", "immediate", "12/12", "17,347.8 ms", "12.2×", "982.2 MB"],
    ["manyan v0.22.0", "immediate", "12/12", "24,232.5 ms", "9.2×", "635.6 MB"],
    ["everystate", "immediate", "12/12", "26,521.1 ms", "6.0×", "1,363.5 MB"],
    ["fasttlc v0.6.1", "immediate", "12/12", "29,347.6 ms", "5.5×", "1,893.2 MB"],
    ["warpspec (cold)", "immediate", "12/12", "61,916.6 ms", "4.1×", "1,379.2 MB"],
  ],
  ["left", "left", "right", "right", "right", "right"],
)}

Quick suite, 5 models, 8 workers: tiger-tla ${B.quickSuite} with ${B.quickSuiteRam} peak memory; fasttlc 61.5 ms; warm warpspec 138.8 ms.

Java TLC v1.8.0 was timed in an earlier run on the same VM type: 82.7 s on the examples suite with one model timing out (11 of 12), 10,642 ms on the quick suite, and 1.16 GB to 2.00 GB of peak memory.

Two columns need reading with care.

"Mode" separates two different products. \`warpspec\` compiles each spec ahead of time and caches the result; its warm row measures a run that reuses that cache, and its cold row includes the compile. tiger-tla has no ahead-of-time step, so its one row is both its first run and its hundredth. On this suite the warm cached run is 8% faster than tiger-tla, and the cold run is 13.8 times slower.

"Geomean vs Java TLC" is the geometric mean of per-model speedups, so every model counts equally. "Total" is a sum, so the slowest models dominate it. The two can rank checkers differently, which is why both are shown.
`,
    },
    {
      heading: "Wave 24",
      body: md`
The leaderboard above is the most recent full same-machine run in the repository. One round of optimisation has landed since.

${table(
  ["Platform", "Change reported for Wave 24", "Resulting figure"],
  [
    ["8-vCPU AMD EPYC, examples suite", `${B.wave24Suite2Delta} total time`, `about ${B.wave24Suite2}, down from ${B.suite2}`],
    ["Apple M4 Max", "second round of the ARM64 native JIT", `${B.wave24M4Max} speedup`],
  ],
)}

Applied to the recorded ${B.suite2Ms}, an 18.3% reduction gives 3,664 ms. That puts tiger-tla, with no ahead-of-time step, ahead of the ${B.warpspecWarm} that warm \`warpspec\` recorded in the wave 23 session. The change is in the JIT and the breadth-first search. Peak memory was ${B.suite2Ram} in the recorded run; no newer memory figure has been recorded.

How firmly to hold these: the two Wave 24 figures are the ones reported with the change itself (commit \`c26b466\`). A full leaderboard run for that commit, with per-model times, peak memory and every competitor re-timed on the same VM, has not been added to \`bench/runs/\` yet. Until it is, ${B.suite2} is the number of record and ${B.wave24Suite2} is the expected next one. The comparison with \`warpspec\` in particular crosses two sessions, which the methodology above says not to rely on.
`,
    },
    {
      heading: "Where the time went",
      body: md`
The per-model history shows that the gains are not uniform, and that is informative. Times are in milliseconds on the examples suite with 8 workers.

${table(
  ["Model", "v0.4.0", "v0.9.0", "Speedup"],
  [
    ["`FastPaxos`", "4,899.5", "222.1", "22.1×"],
    ["`TLCSailfish1`", "13,848.6", "804.5", "17.2×"],
    ["`MCbtree`", "2,965.0", "245.9", "12.1×"],
    ["`cf1s_folklore`", "8,316.4", "1,036.0", "8.0×"],
    ["`PaxosCommit`", "2,995.5", "720.6", "4.2×"],
    ["`Barriers`", "189.4", "64.8", "2.9×"],
    ["`MCVoting`", "156.3", "63.2", "2.5×"],
    ["`SpanTree`", "75.5", "33.5", "2.3×"],
    ["`MCBinarySearch`", "121.5", "55.3", "2.2×"],
    ["`EWD998Small`", "1,697.3", "809.4", "2.1×"],
    ["`MCDisruptor_MPMC`", "209.5", "134.2", "1.6×"],
    ["`MCLamportMutex`", "435.1", "295.6", "1.5×"],
    ["**Total**", "**35,909.6**", "**4,485.2**", "**8.0×**"],
  ],
  ["left", "right", "right", "right"],
)}

Going by the notes recorded with each run, the largest factors came from replacing repeated work with a better algorithm: symmetry canonicalisation, memoised recursive operators and streaming subset filters. The smallest are on models already dominated by the plain inner loop, where the remaining gains come from the bytecode VM and the JIT.

Peak memory fell from 1,194.7 MB to 227.0 MB over the same period, largely through the state representation: flattened rows of 32-bit identifiers and hash-consed values, described in [How tiger-tla is built](/docs/explanation/architecture).

Progress was not monotonic. Between two consecutive recorded runs the suite total moved from 4,420 ms to 5,352 ms while the anchor moved the same way, from 10.9 s to 12.3 s. A step like that is what a slower VM looks like, and it is the reason the log keeps an anchor at all.
`,
    },
    {
      heading: "What the numbers do not say",
      body: md`
- **They are not your model.** Twelve examples is a sample. A spec dominated by one expensive operator, or by liveness over a huge graph, can behave very differently. The only benchmark that predicts your CI time is your spec.
- **They are one machine class.** The table is x86_64 with 8 cores. Core count, memory bandwidth and whether the native JIT exists for the target all change the picture. On targets without a JIT the general tier runs its bytecode VM.
- **They compare default behaviour.** Every checker ran with identical configurations and no opt-in reductions. \`--por\`, \`--auto-symmetry\` and \`--symbolic\` can shrink a problem by orders of magnitude and are not in these numbers.
- **Competitors move.** The other checkers were timed at the versions shown, on the date shown. Each of them is under active development.
- **Fast is not the same as right.** The pass criterion ties every result to Java TLC's state count, and the wider correctness argument rests on the test suites and differential fuzzing, not on the benchmark.

The raw results for every run, including the checkers left out of the table above, are in \`bench/PROGRESSION.md\` and \`bench/runs/\` in the [repository](${FACTS.repo}).
`,
    },
  ],
});
