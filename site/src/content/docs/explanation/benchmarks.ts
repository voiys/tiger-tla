import { FACTS } from "../facts.ts";
import { defineDoc, md, table } from "../support.ts";

const B = FACTS.bench;

/**
 * CPU numbers are copied from bench/PROGRESSION.md, run 16 `waves25-28`
 * (2026-12-09T11:30:46Z), raw artifact
 * bench/runs/2026-12-09_113046_waves25-28.json. GPU numbers come from a
 * separate Apple M4 Max Metal 3.1 scaling run and are never mixed with CPU.
 */
export const benchmarks = defineDoc({
  quadrant: "explanation",
  slug: "benchmarks",
  title: "Benchmarks and methodology",
  description:
    "What tiger-tla CPU and GPU benchmarks measure, how same-machine runs are set up, the recorded v0.10.0 CPU leaderboard, separate Metal GPU scaling, and limits.",
  directAnswer:
    `On an ${B.host}, tiger-tla ${FACTS.version} checks 12 models from tlaplus/Examples on CPU in ${B.suite2} using ${B.suite2Ram} of peak memory, the fastest instant-start time and lowest RAM in the suite. On Apple Silicon, opt-in Metal GPU BFS is benchmarked separately up to 60.5 million states.`,
  keywords: ["benchmarks", "performance", "methodology", "amd epyc", "m4 max", "metal", "gpu", "warpspec", "java tlc", "peak memory", "speedup", "tlaplus/Examples"],
  order: 2,
  relatedPaths: ["/docs/explanation/architecture", "/docs/explanation/por-and-symbolic", "/docs/guides/large-state-spaces", "/docs/guides/migrate-from-tlc"],
  sections: [
    {
      heading: "What is being measured",
      body: md`
A benchmark number for a model checker answers a narrow question: how long does this binary take, start to finish, to exhaustively check this model with this configuration on this machine? Everything outside that sentence is not in the number.

To keep comparisons strictly apples-to-apples, benchmarks are split into **five separate buckets** that are never mixed in the same ranked table:

${table(
  ["Bucket", "Execution class", "What it stresses"],
  [
    ["**1A · Immediate CPU (Quick)**", "Cold start, zero cache, 5 small models + `Store` bug gate", "Startup, parsing and fixed overhead in a developer test loop."],
    ["**1B · Immediate CPU (Examples)**", "Cold start, zero cache, 12 `tlaplus/Examples` models", "Steady-state CPU throughput, visited-set RAM and liveness."],
    ["**2 · Warm / AOT-Compiled CPU**", "Pre-compiled spec cache or `--cache` incremental runs", "Inner-loop speed after paying an ahead-of-time compile step (always paired with cold compile time)."],
    ["**3 · GPU Explicit-State BFS**", "Hardware-partitioned (Apple Silicon Metal; future CUDA / ROCm)", "Wide, multi-million-state bit-packed safety spaces."],
    ["**4 & 5 · Symbolic / Non-TLA+**", "SMT/IC3/POR/auto-symmetry (4) and non-`.tla` DSLs like `spock` (5)", "Unbounded proofs, certified reductions and non-drop-in frontends."],
  ],
)}

**Mandatory Correctness Qualification Gate:** Except for \`Java TLC v1.8.0\` (pinned separately as the **Reference Oracle**), a checker must achieve 100% distinct-state and verdict parity on every model in a bucket (plus the \`Store\` safety bug gate in Bucket 1A) to enter the ranked table. Checkers that fail any model or bug gate are excluded from rankings and listed in a **Did Not Qualify** table with the exact failure reason.

The twelve examples in Bucket 1B are \`MCLamportMutex\`, \`Barriers\`, \`MCVoting\`, \`MCBinarySearch\`, \`MCDisruptor_MPMC\`, \`PaxosCommit\`, \`EWD998Small\`, \`MCbtree\`, \`FastPaxos\`, \`SpanTree\`, \`cf1s_folklore\` and \`TLCSailfish1\`. They come from the public repository maintained by the TLA+ community, not from this project.
`,
    },
    {
      heading: "How a run is set up",
      body: md`
${table(
  ["Parameter", "Value"],
  [
    ["Machine", "A fresh 8-vCPU AMD EPYC Linux VM with 16 GB RAM (15,990 MiB), Linux 6.8, created for the run and deleted afterwards"],
    ["Workers", "8 for every checker"],
    ["Timing", "Wall-clock time of the whole process, median of 3 runs, with the checkers interleaved"],
    ["Memory", "Peak resident set size of the process, from `/usr/bin/time`"],
    ["Inputs", "The same `.tla` and `.cfg` files for every checker"],
    ["Pass criterion", "Distinct-state count and verdict equal to Java TLC v1.8.0"],
  ],
)}

Three of these choices carry most of the weight.

**Same machine, same run.** Cloud VMs of one type are not equally fast. The log shows it directly: \`tla-next\`, timed alongside as an anchor in every run, ranged from 10.9 s to 20.9 s on the examples suite across sixteen runs. A number from one VM cannot be compared with a number from another, so every checker in a leaderboard is timed on the same VM in the same session.

**Interleaved medians.** Running checker A three times and then checker B three times lets a noisy neighbour penalise one of them. Interleaving spreads the noise, and the median discards the worst of it.

**A result that does not match TLC does not count.** Speed is only interesting for correct answers. A checker that reports a different number of distinct states has explored a different state space, and its time is the time for some other problem. Checkers that failed a model are shown with their pass count and are not ranked on total time.
`,
    },
    {
      heading: "CPU leaderboards (Buckets 1 and 2)",
      body: md`
Run 16 (\`waves25-28\`, v${FACTS.version}), recorded 2026-12-09 on an 8-vCPU AMD EPYC Linux VM, 8 workers.

### Bucket 1B · Immediate CPU (\`tlaplus/Examples\`, 12 models, cold start)

Only checkers passing **12/12** exact Java TLC parity qualify for ranking:

${table(
  ["Rank", "Checker", "Passed", "Total", "Geomean vs Java TLC", "Peak memory"],
  [
    ["1", "**tiger-tla**", "12/12", `**${B.suite2Ms}**`, `${B.geomeanVsTlc}`, "227.1 MB"],
    ["2", "tlx", "12/12", "7,363.5 ms", "13.7×", "670.5 MB"],
    ["3", "tla-next v0.5.0", "12/12", "19,738.4 ms", "10.2×", "988.1 MB"],
    ["4", "manyan v0.22.0", "12/12", "30,088.1 ms", "6.6×", "632.0 MB"],
    ["5", "everystate", "12/12", "30,883.8 ms", "4.6×", "1,350.4 MB"],
    ["6", "fasttlc v0.6.1", "12/12", "35,345.5 ms", "4.2×", "1,881.4 MB"],
    ["7", "taehoon-tlc-rs", "12/12", "42,036.4 ms", "5.0×", "1,283.0 MB"],
    ["oracle", "Java TLC v1.8.0", "11/12", "77,810.2 ms*", "1.0×", "1,856.9 MB"],
  ],
  ["right", "left", "right", "right", "right", "right"],
)}

**Did Not Qualify — Bucket 1B (Failed Correctness / Completeness Gate):** \`warpspec-cold\` (11/12: \`MCBinarySearch\` timeout), \`tla-mc\` (10/12: \`cf1s_folklore\`, \`TLCSailfish1\` errors), \`diodor\` (7/12: 5 errors).

### Bucket 1A · Immediate CPU (Quick suite, 5 models + \`Store\` bug gate)

Qualified (**5/5** exact parity and \`Store\` violation exit 12): **#1 tiger-tla ${B.quickSuite}** (${B.quickSuiteRam}), #2 fasttlc 93.6 ms (35.4 MB), #3 diodor 1,047.2 ms, #4 everystate 1,324.6 ms, #5 manyan 1,431.5 ms, #6 warpspec-cold 3,042.0 ms, #7 taehoon-tlc-rs 8,643.2 ms. Reference oracle: Java TLC v1.8.0 10,206.4 ms (1,173.2 MB).

**Did Not Qualify — Bucket 1A:** \`tla-next\` (failed \`Store\` bug gate: error), \`tlx\` (4/5: \`Philosophers\` distinct-state count mismatch), \`tla-mc\` (4/5: \`Pipeline36\` error).

### Bucket 2A · Warm / AOT-Compiled CPU (Pre-compiled spec cache)

Tracked separately from immediate execution because a separate ahead-of-time compilation step precedes the timed run:

${table(
  ["Checker", "Suite", "Passed", "Warm run", "Cold compile + run", "Peak memory"],
  [
    ["warpspec (warm)", "Examples (12)", "12/12", "4,117.3 ms", "35,949.7 ms* (11/12)", "374.1 MB"],
    ["warpspec (warm)", "Quick (5)", "5/5", "216.0 ms", "3,042.0 ms", "29.4 MB"],
  ],
  ["left", "left", "right", "right", "right", "right"],
)}

"Geomean vs Java TLC" is the geometric mean of per-model speedups, so every model counts equally. "Total" is a sum, so the slowest models dominate it. Non-TLA+ frontends such as \`spock\` (Bucket 5, 4/13 passing on paired \`.spock\` translations) are logged separately in \`bench/PROGRESSION.md\`.
`,
    },
    {
      heading: "Bucket 3 · GPU benchmarks (Apple Silicon Metal)",
      body: md`
GPU runs are tracked separately from CPU benchmarks because they target different hardware (unified-memory Apple Silicon Metal 3.1 via \`--gpu\`) and scale on wide, multi-million-state bit-packed safety models rather than tiny or liveness-bound models.

Measured on an Apple M4 Max (40 GPU cores, macOS ARM64, Metal 3.1, median of 3 runs via \`bench/gpu_bench.py\`, zero-copy unified memory, 2-pass lock-free wide commit, 10/10 exact parity against CPU BFS):

${table(
  ["Model", "Distinct states", "Metal wall time", "Throughput", "Parity"],
  [
    ["`Commit (8P)`", "1,686,433", "50.5 ms", "33.4M states/s", "exact"],
    ["`Commit (9P)`", "10,097,891", "238.3 ms", "42.4M states/s", "exact"],
    ["`Commit (10P)`", "60,526,249", "3,917.7 ms", "15.5M states/s", "exact"],
    ["`Philosophers N=6`", "1,356,113", "77.5 ms", "17.5M states/s", "exact"],
    ["`Philosophers N=7`", "14,267,241", "335.6 ms", "42.5M states/s", "exact"],
    ["`PaxosCommit (2RM)`", "1,321,761", "202.0 ms", "6.5M states/s", "exact"],
    ["`MCLamportMutex`", "724,274", "358.5 ms", "2.0M states/s", "exact"],
    ["`Grid4D (64^4)`", "16,777,216", "360.3 ms", "46.6M states/s", "exact"],
  ],
  ["left", "right", "right", "right", "left"],
)}

Each Metal run currently includes a ~25-45 ms cold MSL shader compile, so tiny models stay faster on CPU while wide multi-million-state models pull ahead on GPU (reaching 46.6M states/s on \`Grid4D\` and 42.5M states/s on \`Philosophers N=7\`). Specs with temporal liveness \`PROPERTIES\` or unsupported constructs fall back automatically to the CPU engine. CUDA C++ kernels can be inspected with \`--dump-gpu-kernel cuda\`.
`,
    },
    {
      heading: "Where the CPU time went",
      body: md`
The per-model CPU history shows that the gains are not uniform, and that is informative. Times are in milliseconds on the examples suite with 8 workers on 8-vCPU AMD EPYC Linux VMs.

${table(
  ["Model", "v0.4.0", "v0.10.0", "Speedup"],
  [
    ["`TLCSailfish1`", "13,848.6", "737.7", "18.8×"],
    ["`FastPaxos`", "4,899.5", "289.3", "16.9×"],
    ["`MCbtree`", "2,965.0", "256.5", "11.6×"],
    ["`cf1s_folklore`", "8,316.4", "807.1", "10.3×"],
    ["`SpanTree`", "75.5", "17.6", "4.3×"],
    ["`PaxosCommit`", "2,995.5", "738.7", "4.1×"],
    ["`EWD998Small`", "1,697.3", "628.8", "2.7×"],
    ["`MCVoting`", "156.3", "67.4", "2.3×"],
    ["`Barriers`", "189.4", "102.8", "1.8×"],
    ["`MCLamportMutex`", "435.1", "318.8", "1.4×"],
    ["`MCBinarySearch`", "121.5", "95.6", "1.3×"],
    ["`MCDisruptor_MPMC`", "209.5", "171.3", "1.2×"],
    ["**Total**", "**35,909.6**", "**4,231.6**", "**8.5×**"],
  ],
  ["left", "right", "right", "right"],
)}

Going by the notes recorded with each run, the largest factors came from replacing repeated work with a better algorithm: symmetry canonicalisation, memoised recursive operators, streaming subset filters, and initial-state tableau pruning for liveness. The smallest are on models already dominated by the plain inner loop, where the remaining gains come from the bytecode VM and the native x86_64/ARM64 JITs.

Peak memory fell from 1,194.7 MB to 227.1 MB over the same period, largely through the state representation: flattened rows of 32-bit identifiers and hash-consed values, described in [How tiger-tla is built](/docs/explanation/architecture).

Progress was not monotonic. Between two consecutive recorded runs the suite total moved from 4,420 ms to 5,352 ms while the anchor moved the same way, from 10.9 s to 12.3 s. A step like that is what a slower VM looks like, and it is the reason the log keeps an anchor at all.
`,
    },
    {
      heading: "What the numbers do not say",
      body: md`
- **They are not your model.** Twelve examples is a sample. A spec dominated by one expensive operator, or by liveness over a huge graph, can behave very differently. The only benchmark that predicts your CI time is your spec.
- **CPU and GPU are different regimes.** The CPU leaderboard is x86_64 with 8 cores; the GPU table is Apple M4 Max Metal 3.1 on wide bit-packed safety specs. Core count, memory bandwidth and whether the native JIT or Metal GPU applies all change the picture.
- **They compare default behaviour.** Every checker ran with identical configurations and no opt-in reductions. \`--por\`, \`--auto-symmetry\`, \`--symbolic\` and \`--portfolio\` can change a problem by orders of magnitude and are not in these numbers.
- **Competitors move.** The other checkers were timed at the versions shown, on the date shown. Each of them is under active development.
- **Fast is not the same as right.** The pass criterion ties every result to Java TLC's state count, and the wider correctness argument rests on the 900-test suite, official Foundation validation corpora and FuzzTLA differential fuzzing (0 wrong verdicts across 2,650+ specs), not on the benchmark.

The raw results for every CPU run, including the checkers left out of the table above, are in \`bench/PROGRESSION.md\` and \`bench/runs/\` in the [repository](${FACTS.repo}).
`,
    },
  ],
});
