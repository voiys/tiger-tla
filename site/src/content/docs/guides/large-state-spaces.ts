import { defineDoc, md, table } from "../support.ts";

export const largeStateSpaces = defineDoc({
  quadrant: "guides",
  slug: "large-state-spaces",
  title: "Check large state spaces",
  description:
    "Finish checks too slow or too big for RAM: workers, the -store disk frontier, -fpmem, checkpoints and -recover, --auto-symmetry, --por and bounded runs.",
  directAnswer:
    "When a check is too slow, add `-workers auto`. When it runs out of memory, add `-store DIR` to keep the frontier on disk and `-fpmem` to cap fingerprint RAM. For runs that take hours, add `-checkpoint` and resume with `-recover`. To explore fewer states, try `--auto-symmetry` or `--por`; each reports whether it applied.",
  keywords: ["large", "state space", "memory", "out of memory", "store", "fpmem", "checkpoint", "recover", "symmetry", "por", "workers", "disk"],
  order: 5,
  relatedPaths: ["/docs/explanation/por-and-symbolic", "/docs/reference/cli", "/docs/explanation/architecture", "/docs/tutorials/ci-verification"],
  sections: [
    {
      heading: "Pick the fix for your symptom",
      body: md`
${table(
  ["Symptom", "Do this"],
  [
    ["One core busy, the rest idle", "[Use every core](#use-every-core)"],
    ["Memory grows until the process is killed", "[Move the frontier to disk](#move-the-frontier-to-disk)"],
    ["The run takes hours and the machine may restart", "[Checkpoint and resume](#checkpoint-and-resume)"],
    ["The model has interchangeable nodes or independent processes", "[Explore fewer states](#explore-fewer-states)"],
    ["A constant range is far too large to enumerate", "[Prove it without enumerating](#prove-it-without-enumerating)"],
    ["You need an answer now and a partial one will do", "[Bound or sample the search](#bound-or-sample-the-search)"],
    ["CI repeats the same long check", "[Skip work that is already done](#skip-work-that-is-already-done)"],
  ],
)}
`,
    },
    {
      heading: "Use every core",
      body: md`
The default is one worker. Ask for one per core:

\`\`\`sh
ttla -workers auto Spec.tla
\`\`\`

Or give a number from 1 to 1024, for example to leave cores free on a shared machine: \`-workers 6\`. The state counts and the verdict do not depend on the worker count.
`,
    },
    {
      heading: "Move the frontier to disk",
      body: md`
Point \`-store\` at a directory on a fast disk with room to spare:

\`\`\`sh
ttla -workers auto -store /mnt/scratch/spec-state Spec.tla
\`\`\`

The queue of states still to explore is written there in checksummed 64 KiB chunks instead of being held in RAM.

The set of fingerprints of visited states stays in memory. Cap it with \`-fpmem\`:

\`\`\`sh
# at most 8192 MiB of fingerprint RAM
ttla -workers auto -store /mnt/scratch/spec-state -fpmem 8192 Spec.tla
\`\`\`

A value between 0 and 1 is read as a fraction of 4096 MiB, so \`-fpmem 0.25\` means 1024 MiB. \`-fpmem\` has an effect only together with \`-store\`.

> [!TIP]
> Shrink the model before you buy disk. Halving a constant such as the number of nodes often removes orders of magnitude of states, and most design bugs show up in the small model.
`,
    },
    {
      heading: "Checkpoint and resume",
      body: md`
Write a checkpoint on a timer, in minutes:

\`\`\`sh
ttla -workers auto -store /mnt/scratch/spec-state -checkpoint 15 Spec.tla
\`\`\`

or every N levels of the breadth-first search:

\`\`\`sh
ttla -workers auto -store /mnt/scratch/spec-state --checkpoint-levels 2 Spec.tla
\`\`\`

Checkpoints are written atomically as \`checkpoint.tgrd\` (plus \`ckpt_trace.tgrd\`) in the \`-store\` directory. Without \`-store\` they go to the \`-metadir\` directory, and without that to \`./states\`.

After an interruption, resume from the same directory:

\`\`\`sh
ttla -workers auto -recover /mnt/scratch/spec-state Spec.tla
\`\`\`

The resumed run reports the same totals as an uninterrupted one. If the directory holds no usable checkpoint, the run stops with \`Checkpoint recovery failed\` and exit code 255 instead of starting over silently.

Use the same spec and \`.cfg\` for the resumed run as for the original.
`,
    },
    {
      heading: "Explore fewer states",
      body: md`
Both reductions are opt-in, apply to safety checks, and print one line saying whether they took effect.

**Interchangeable values.** When a constant is a set of model values that the spec treats alike (nodes, clients, processes), add \`--auto-symmetry\`:

\`\`\`sh
ttla --auto-symmetry Votes.tla
\`\`\`

\`\`\`text
Auto-symmetry (--auto-symmetry): active (1 block(s), 8 model values).
286 states generated, 45 distinct states found, 0 states left on queue.
\`\`\`

The same model without the flag has 6,561 distinct states. No \`SYMMETRY\` entry or \`Permutations\` definition is needed.

**Independent actions.** When processes mostly touch their own variables, add \`--por\`:

\`\`\`sh
ttla --por Indep.tla
\`\`\`

\`\`\`text
Mode B (--por): active (3 components, 2 invisible, 6 ample commits).
10 states generated, 10 distinct states found, 0 states left on queue.
\`\`\`

Without the flag that model has 64 distinct states.

When a reduction cannot be applied soundly it falls back to the full search and says why:

\`\`\`text
Mode B (--por): falling back to Mode A (all action components are visible to invariants).
Auto-symmetry (--auto-symmetry): falling back to unreduced (checkpoint/recover active).
\`\`\`

Things to know before you combine flags:

- \`--auto-symmetry\` falls back when \`-checkpoint\`, \`--checkpoint-levels\` or \`-recover\` is in use, when liveness or fairness is checked, when the \`.cfg\` already has \`SYMMETRY\`, \`ALIAS\` or \`POSTCONDITION\`, with \`-continue\`, and when \`--por\` is also given. Pick one reduction per run.
- \`--por\` falls back when temporal properties are checked, when the \`.cfg\` has \`SYMMETRY\`, \`VIEW\`, \`CONSTRAINT\`, \`ACTION_CONSTRAINT\` or \`POSTCONDITION\`, with \`-dump\` or \`-continue\`, when every group of actions writes a variable an invariant reads, and when all actions are connected through shared variables.
- A fallback is not an error. The exit code and the verdict are those of the full search.

With \`-json\`, read \`auto_sym_active\` and \`por_active\` to confirm from a script that the reduction applied.
`,
    },
    {
      heading: "Prove it without enumerating",
      body: md`
A spec whose size comes from integer ranges (balances up to a billion, counters with no bound) can be checked without visiting states:

\`\`\`sh
ttla --symbolic Bank.tla
\`\`\`

\`\`\`text
Symbolic mode (--symbolic): Proved safe for all depths via k-induction (k=0).
\`\`\`

This works for specs built from integers and Booleans with linear arithmetic. Read the message, not only the exit code: a run that ends with \`Proved bounded-safe up to k=32; unbounded proof open.\` also exits 0, but covers only the first 32 steps. When and why that happens is covered in [POR, symmetry and symbolic checking](/docs/explanation/por-and-symbolic).
`,
    },
    {
      heading: "Bound or sample the search",
      body: md`
When finishing is not possible, decide what partial answer you want.

Stop the breadth-first search at a depth. Every behaviour up to that many steps is checked:

\`\`\`sh
ttla -workers auto -dfid 20 Spec.tla
\`\`\`

The summary line then shows a non-zero "states left on queue", which is the sign that the search was cut off.

Or follow random behaviours instead of all of them:

\`\`\`sh
ttla -simulate num=10000 -depth 200 -seed 7 Spec.tla
\`\`\`

This runs 10,000 random behaviours of up to 200 steps. A violation it finds is real; finding none proves nothing. Keep the \`-seed\` so a failure can be reproduced.

To cut the state space in the model itself, add a \`CONSTRAINT\` to the \`.cfg\` naming a state predicate; states that fail it are not explored further.
`,
    },
    {
      heading: "Skip work that is already done",
      body: md`
\`\`\`sh
ttla -workers auto --cache Spec.tla
\`\`\`

The first run stores two files in \`.tgr_cache\`. A second run with nothing changed returns the stored result. A run where only \`INVARIANT\` or \`PROPERTY\` entries changed reuses the stored state space and evaluates just those.

Use \`--cache-dir DIR\` to put the cache somewhere your CI system preserves. The setup for GitHub Actions is in [Verify specs in CI](/docs/tutorials/ci-verification).
`,
    },
    {
      heading: "Double-check a very large run",
      body: md`
Visited states are remembered by fingerprint, and every successful run prints an estimate of the chance that two different states shared one:

\`\`\`text
  calculated (optimistic):  val = 1.2E-11
\`\`\`

If that number is not small enough for you, make the checker compare full states whenever fingerprints match:

\`\`\`sh
ttla -workers auto --exact-keys Spec.tla
\`\`\`
`,
    },
  ],
});
