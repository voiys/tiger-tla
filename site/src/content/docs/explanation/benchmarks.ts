import { FACTS } from "../facts.ts";
import { defineDoc, md, table } from "../support.ts";

const B = FACTS.bench;

/**
 * CPU numbers are copied from bench/PROGRESSION.md, run 17 `w29-full-gates-aot`
 * (2026-12-09T20:20:04Z), raw artifact
 * bench/runs/2026-12-09_202004_w29-full-gates-aot.json. GPU numbers come from a
 * separate Apple M4 Max Metal 3.1 run (`bench/GPU_PROGRESSION.md`, run 2) and
 * are never mixed with CPU. Symbolic/reduction/cache numbers come from
 * `bench/SYMBOLIC_PROGRESSION.md`.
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
    ["**1A · Immediate CPU (Quick)**", "Cold start, zero cache, 5 small models + 3 bug gates (`Store`, `DeadlockGate`, `LivenessGate`)", "Startup, parsing and fixed overhead in a developer test loop."],
    ["**1B · Immediate CPU (Examples)**", "Cold start, zero cache, 12 `tlaplus/Examples` models + 3 bug gates", "Steady-state CPU throughput, visited-set RAM and liveness."],
    ["**2 · Warm / AOT-Compiled CPU**", "Pre-compiled spec cache (`--aot`, `warpspec-warm`) or `--cache` incremental runs (2B)", "Inner-loop speed after paying an ahead-of-time compile step (always paired with cold compile time)."],
    ["**3 · GPU Explicit-State BFS**", "Hardware-partitioned (Apple Silicon Metal; future CUDA / ROCm)", "Wide, multi-million-state bit-packed safety spaces."],
    ["**4 & 5 · Symbolic / Non-TLA+**", "SMT/IC3/POR/auto-symmetry (4A/4B) and non-`.tla` DSLs like `spock` (5)", "Unbounded proofs, certified reductions and non-drop-in frontends."],
  ],
)}

**Mandatory Correctness Qualification Gate:** Except for \`Java TLC v1.8.0\` (pinned separately as the **Reference Oracle**), a checker must achieve 100% distinct-state and verdict parity on every model in a bucket **and** pass all three bug gates (\`Store\` safety \`rc=12\`, \`DeadlockGate\` \`rc=11\`, \`LivenessGate\` \`rc=13\`) to enter the ranked table. Checkers that fail any model or bug gate are excluded from rankings and listed in a **Did Not Qualify** table with the exact failure reason.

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
Run 17 (\`w29-full-gates-aot\`, v${FACTS.version}), recorded 2026-12-09 on an 8-vCPU AMD EPYC Linux VM, 8 workers.

### Bucket 1B · Immediate CPU (\`tlaplus/Examples\`, 12 models, cold start)

Only checkers passing **12/12** exact Java TLC parity **and** all 3 bug gates (\`Store\`, \`DeadlockGate\`, \`LivenessGate\`) qualify for ranking:

${table(
  ["Rank", "Checker", "Passed", "Total", "Geomean vs Java TLC", "Peak memory"],
  [
    ["1", "**tiger-tla**", "12/12", `**${B.suite2Ms}**`, `${B.geomeanVsTlc}`, "227.1 MB"],
    ["2", "tlx", "12/12", "5,995.3 ms", "14.3×", "650.3 MB"],
    ["3", "manyan v0.22.0", "12/12", "20,661.8 ms", "8.4×", "635.8 MB"],
    ["4", "everystate", "12/12", "23,614.9 ms", "5.6×", "1,345.2 MB"],
    ["5", "fasttlc v0.6.1", "12/12", "26,992.1 ms", "5.1×", "1,881.8 MB"],
    ["6", "taehoon-tlc-rs", "12/12", "32,875.0 ms", "5.4×", "1,282.9 MB"],
    ["7", "warpspec (cold)", "12/12", "57,941.4 ms", "4.0×", "1,379.2 MB"],
    ["oracle", "Java TLC v1.8.0", "11/12", "72,284.0 ms*", "1.0×", "2,472.8 MB"],
  ],
  ["right", "left", "right", "right", "right", "right"],
)}

**Did Not Qualify — Bucket 1B (Failed Correctness / Bug Gate):** \`tla-next\` (12/12 Examples, failed \`Store\` bug gate: \`rc=1\`, expected \`12\`), \`tla-mc\` (10/12 + failed \`DeadlockGate\` and \`LivenessGate\`), \`diodor\` (7/12: 5 errors).

### Bucket 1A · Immediate CPU (Quick suite, 5 models + 3 bug gates)

Qualified (**5/5** exact parity and all 3 bug gates — \`Store\` \`rc=12\`, \`DeadlockGate\` \`rc=11\`, \`LivenessGate\` \`rc=13\`): **#1 tiger-tla ${B.quickSuite}** (${B.quickSuiteRam}), #2 fasttlc 63.4 ms (35.6 MB), #3 diodor 800.7 ms, #4 everystate 931.7 ms, #5 manyan 1,039.8 ms, #6 warpspec-cold 2,600.4 ms, #7 taehoon-tlc-rs 6,135.5 ms. Reference oracle: Java TLC v1.8.0 8,461.8 ms (1,264.9 MB).

**Did Not Qualify — Bucket 1A:** \`tla-next\` (failed \`Store\` bug gate: \`rc=1\`), \`tlx\` (4/5: \`Philosophers\` distinct-state count mismatch), \`tla-mc\` (4/5: \`Pipeline36\` error + failed \`DeadlockGate\` and \`LivenessGate\`).

### Bucket 2A · Warm / AOT-Compiled CPU (Pre-compiled spec cache)

Tracked separately from immediate execution because a separate ahead-of-time compilation step precedes the timed run:

${table(
  ["Checker", "Suite", "Passed", "Warm run", "Cold compile + run", "Peak memory"],
  [
    ["warpspec (warm)", "Examples (12)", "12/12", "2,825.1 ms", "57,941.4 ms", "327.7 MB"],
    ["tiger-tla (--aot)", "Examples (12)", "12/12", "7,501.1 ms", "14,139.0 ms", "228.9 MB"],
    ["warpspec (warm)", "Quick (5)", "5/5", "149.6 ms", "2,600.4 ms", "29.7 MB"],
    ["tiger-tla (--aot)", "Quick (5)", "5/5", "1,061.9 ms", "2,225.2 ms", "19.4 MB"],
  ],
  ["left", "left", "right", "right", "right", "right"],
)}

"Geomean vs Java TLC" is the geometric mean of per-model speedups, so every model counts equally. "Total" is a sum, so the slowest models dominate it. Non-TLA+ frontends such as \`spock\` (Bucket 5, 4/13 passing on paired \`.spock\` translations) and symbolic/reduction/incremental-cache runs (Buckets 4A/4B/2B, 36/36 parity in \`bench/SYMBOLIC_PROGRESSION.md\`) are logged separately in the repository.
`,
    },
    {
      heading: "Bucket 3 · GPU benchmarks (Apple Silicon Metal)",
      body: md`
GPU runs are tracked separately from CPU benchmarks because they target different hardware (unified-memory Apple Silicon Metal 3.1 via \`--gpu\`) and scale on wide, multi-million-state bit-packed safety models rather than tiny or liveness-bound models.

Measured on an Apple M4 Max (40 GPU cores, macOS ARM64, Metal 3.1, median of 3 runs via \`bench/gpu_bench.py\`: dense 1-bit bitmap for <= 26-bit spaces, GPU parallel \`rehash_table\`, chunked 2-pass wide commit, \`MTLBinaryArchive\` shader cache, 10/10 exact parity against CPU BFS):

${table(
  ["Model", "Distinct states", "Cold wall", "Warm wall", "Cold throughput", "Parity"],
  [
    ["`Grid4D (64^4)`", "16,777,216", "69.7 ms", "65.4 ms", "240.8M states/s", "exact"],
    ["`Philosophers N=7`", "14,267,241", "150.4 ms", "149.1 ms", "94.8M states/s", "exact"],
    ["`Commit (10P)`", "60,526,249", "725.4 ms", "730.0 ms", "83.4M states/s", "exact"],
    ["`Commit (9P)`", "10,097,891", "126.7 ms", "123.3 ms", "79.7M states/s", "exact"],
    ["`Commit (8P)`", "1,686,433", "49.6 ms", "49.1 ms", "34.0M states/s", "exact"],
    ["`Philosophers N=6`", "1,356,113", "62.3 ms", "65.1 ms", "21.8M states/s", "exact"],
    ["`PaxosCommit (2RM)`", "1,321,761", "103.9 ms", "99.5 ms", "12.7M states/s", "exact"],
    ["`MCLamportMutex`", "724,274", "168.9 ms", "168.6 ms", "4.3M states/s", "exact"],
  ],
  ["left", "right", "right", "right", "right", "left"],
)}

With the dense 1-bit bitmap, parallel GPU rehashing and \`MTLBinaryArchive\` caching, \`Grid4D\` reaches **240.8M states/s** cold (**256.5M states/s** warm), \`Philosophers N=7\` reaches **94.8M states/s**, and 60.5M-state \`Commit (10P)\` finishes in **725.4 ms** (**83.4M states/s**). Specs with temporal liveness \`PROPERTIES\` or unsupported constructs fall back automatically to the CPU engine. CUDA C++ kernels can be inspected with \`--dump-gpu-kernel cuda\`.
`,
    },
    {
      heading: "Where the CPU time went",
      body: md`
The per-model CPU history shows that the gains are not uniform, and that is informative. Times are in milliseconds on the examples suite with 8 workers on 8-vCPU AMD EPYC Linux VMs.

${table(
  ["Model", "v0.4.0", "Current", "Speedup"],
  [
    ["`FastPaxos`", "4,899.5", "181.4", "27.0×"],
    ["`TLCSailfish1`", "13,848.6", "636.0", "21.8×"],
    ["`cf1s_folklore`", "8,316.4", "576.6", "14.4×"],
    ["`MCbtree`", "2,965.0", "206.1", "14.4×"],
    ["`SpanTree`", "75.5", "10.7", "7.0×"],
    ["`PaxosCommit`", "2,995.5", "671.6", "4.5×"],
    ["`EWD998Small`", "1,697.3", "567.4", "3.0×"],
    ["`Barriers`", "189.4", "71.8", "2.6×"],
    ["`MCDisruptor_MPMC`", "209.5", "100.6", "2.1×"],
    ["`MCVoting`", "156.3", "78.8", "2.0×"],
    ["`MCLamportMutex`", "435.1", "268.6", "1.6×"],
    ["`MCBinarySearch`", "121.5", "94.0", "1.3×"],
    ["**Total**", "**35,909.6**", "**3,463.7**", "**10.4×**"],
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
- **Fast is not the same as right.** The pass criterion ties every result to Java TLC's state count and all 3 bug gates, and the wider correctness argument rests on the 950+ test suite, official Foundation validation corpora and FuzzTLA differential fuzzing (0 wrong verdicts across 3,150+ specs), not on the benchmark.

The raw results for every CPU run, including the checkers left out of the table above, are in \`bench/PROGRESSION.md\` and \`bench/runs/\` in the [repository](${FACTS.repo}).
`,
    },
  ],
});
