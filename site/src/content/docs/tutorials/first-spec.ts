import { FACTS } from "../facts.ts";
import { defineDoc, md } from "../support.ts";

export const firstSpec = defineDoc({
  quadrant: "tutorials",
  slug: "first-spec",
  title: "Your first spec: find a bug, fix it, verify it",
  description:
    "A five-minute walkthrough: install tiger-tla, write a two-worker counter, watch the checker find a lost update, fix one line and verify.",
  directAnswer:
    "In this tutorial you install tiger-tla, write a 29-line TLA+ spec of two workers incrementing a shared counter, and run the checker. It finds a lost update in 5 steps and exits with code 12. You change one line, run it again, and get exit code 0 with 13 distinct states checked.",
  keywords: ["tutorial", "getting started", "install", "first spec", "invariant", "counterexample", "diff-trace", "lost update"],
  order: 1,
  relatedPaths: ["/learn/01-states", "/docs/tutorials/ci-verification", "/docs/reference/cli", "/docs/reference/tla-syntax"],
  sections: [
    {
      heading: "What you will do",
      body: md`
You will model two workers that each read a shared counter, add one, and write it back. You will state the rule "when both are done, the counter is 2", let the checker break it, and then fix the design.

You need a terminal and a text editor. Nothing else: no Java, no account, no prior TLA+.
`,
    },
    {
      heading: "1. Install",
      body: md`
On macOS or Linux:

\`\`\`sh
${FACTS.install.unix}
\`\`\`

On Windows, in PowerShell:

\`\`\`powershell
${FACTS.install.windows}
\`\`\`

Check that it runs:

\`\`\`sh
ttla -version
\`\`\`

\`\`\`text
ttla ${FACTS.version} (tiger-tla)
\`\`\`

If the command is not found, the installer printed the directory to add to your \`PATH\`. Add it and try again.
`,
    },
    {
      heading: "2. Write the spec",
      body: md`
Make an empty folder and create \`LostUpdate.tla\` in it with exactly this text:

\`\`\`tla
---- MODULE LostUpdate ----
EXTENDS Naturals

Workers == {"w1", "w2"}

VARIABLES counter, pc, local

Init ==
  /\ counter = 0
  /\ pc = [w \in Workers |-> "read"]
  /\ local = [w \in Workers |-> 0]

Read(w) ==
  /\ pc[w] = "read"
  /\ local' = [local EXCEPT ![w] = counter]
  /\ pc' = [pc EXCEPT ![w] = "write"]
  /\ UNCHANGED counter

Write(w) ==
  /\ pc[w] = "write"
  /\ counter' = local[w] + 1
  /\ pc' = [pc EXCEPT ![w] = "done"]
  /\ UNCHANGED local

Next == \E w \in Workers : Read(w) \/ Write(w)

NoLostUpdate ==
  (\A w \in Workers : pc[w] = "done") => counter = 2
====
\`\`\`

Read it top to bottom once:

- \`Init\` is the starting state: counter at 0, both workers about to read.
- \`Read(w)\` copies the counter into the worker's private \`local\`.
- \`Write(w)\` stores \`local + 1\` back into the counter.
- \`Next\` says any worker may take either step, in any order.
- \`NoLostUpdate\` is the rule you want to hold in every reachable state.

Now create \`LostUpdate.cfg\` next to it. This file tells the checker what to run:

\`\`\`cfg
INIT Init
NEXT Next
INVARIANT NoLostUpdate
CHECK_DEADLOCK FALSE
\`\`\`

\`CHECK_DEADLOCK FALSE\` is there because this model is meant to stop once both workers are done.
`,
    },
    {
      heading: "3. Run it and watch it fail",
      body: md`
\`\`\`sh
ttla --diff-trace LostUpdate.tla
\`\`\`

After three header lines you see:

\`\`\`text
Error: Invariant NoLostUpdate is violated.
Error: The behavior up to this point is:
State 1: <Initial predicate>
/\ counter = 0
/\ pc = [w1 |-> "read", w2 |-> "read"]
/\ local = [w1 |-> 0, w2 |-> 0]

State 2: <Read("w1") line 14, col 3 to line 17, col 22 of module LostUpdate>
pc = [w1 |-> "write", w2 |-> "read"]

State 3: <Read("w2") line 14, col 3 to line 17, col 22 of module LostUpdate>
pc = [w1 |-> "write", w2 |-> "write"]

State 4: <Write("w1") line 20, col 3 to line 23, col 20 of module LostUpdate>
/\ counter = 1
/\ pc = [w1 |-> "done", w2 |-> "write"]

State 5: <Write("w2") line 20, col 3 to line 23, col 20 of module LostUpdate>
pc = [w1 |-> "done", w2 |-> "done"]
13 states generated, 12 distinct states found, 3 states left on queue.
The depth of the complete state graph search is 5.
\`\`\`

Now ask the shell for the exit code:

\`\`\`sh
echo $?
\`\`\`

\`\`\`text
12
\`\`\`

12 means an invariant was violated. The checker did not guess: it tried every ordering of the four steps and printed the shortest one that breaks your rule.
`,
    },
    {
      heading: "4. Read the counterexample",
      body: md`
\`--diff-trace\` prints the full first state, then only what changed at each step. Follow it:

1. **State 2 and 3.** Both workers read. Both now hold \`local = 0\`.
2. **State 4.** \`w1\` writes \`0 + 1\`. The counter is 1.
3. **State 5.** \`w2\` writes \`0 + 1\`. The counter is still 1, and both workers are done.

Two increments ran and the counter says 1. That is the lost update. The line to blame is the one \`w2\` ran in state 5: \`counter' = local[w] + 1\` uses a value read before \`w1\` wrote.
`,
    },
    {
      heading: "5. Fix it",
      body: md`
Make the write use the counter as it is at the moment of writing. In \`Write(w)\`, change one line from

\`\`\`tla
  /\ counter' = local[w] + 1
\`\`\`

to

\`\`\`tla
  /\ counter' = counter + 1
\`\`\`

Save the file.
`,
    },
    {
      heading: "6. Verify",
      body: md`
Run the same command again:

\`\`\`sh
ttla --diff-trace LostUpdate.tla
\`\`\`

\`\`\`text
Model checking completed. No error has been found.
  Estimates of the probability that TLC did not check all reachable states
  because two distinct states had the same fingerprint:
  calculated (optimistic):  val = 1.4E-18
15 states generated, 13 distinct states found, 0 states left on queue.
The depth of the complete state graph search is 5.
\`\`\`

\`\`\`sh
echo $?
\`\`\`

\`\`\`text
0
\`\`\`

All 13 reachable states satisfy \`NoLostUpdate\`. "0 states left on queue" tells you the search finished, so this is every state, not a sample.
`,
    },
    {
      heading: "What you did",
      body: md`
You wrote a model, stated a rule, got a concrete five-step failure, changed the design, and proved the rule holds for every interleaving of two workers.

Where to go next:

- Run the same check on every push: [Verify specs in CI](/docs/tutorials/ci-verification).
- Learn the language properly, in the browser, one concept at a time: [Learn TLA+](/learn/01-states).
- Look up any symbol you saw above: [TLA+ and .cfg quick reference](/docs/reference/tla-syntax).
- See every flag and exit code: [CLI reference](/docs/reference/cli).
`,
    },
  ],
});
