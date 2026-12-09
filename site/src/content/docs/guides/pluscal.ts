import { defineDoc, md, table } from "../support.ts";

export const pluscal = defineDoc({
  quadrant: "guides",
  slug: "pluscal",
  title: "Translate and check PlusCal",
  description:
    "Translate a PlusCal algorithm with ttla pcal, check the generated TLA+, add fairness for termination, and keep the translation current in CI.",
  directAnswer:
    "Run `ttla pcal Spec.tla` to translate the PlusCal algorithm inside a module. The TLA+ is written into the same file between the `BEGIN TRANSLATION` and `END TRANSLATION` markers, and a `Spec.cfg` containing `SPECIFICATION Spec` is created when none exists. Then check it with `ttla Spec.tla`.",
  keywords: ["pluscal", "pcal", "translate", "algorithm", "BEGIN TRANSLATION", "fairness", "termination", "pcal.trans", "labels"],
  order: 2,
  relatedPaths: ["/docs/reference/cli", "/docs/reference/tla-syntax", "/docs/guides/migrate-from-tlc", "/docs/guides/editor-lsp"],
  sections: [
    {
      heading: "Translate the algorithm",
      body: md`
Given a module with an algorithm in a comment:

\`\`\`tla
---- MODULE Transfer ----
EXTENDS Integers

(* --algorithm Transfer
variables alice = 10, bob = 0;

process Mover \in 1..2
variables amount = 6;
begin
  Check:
    if alice >= amount then
      Move:
        alice := alice - amount;
        bob := bob + amount;
    end if;
end process;
end algorithm; *)

NoOverdraft == alice >= 0
====
\`\`\`

translate it in place:

\`\`\`sh
ttla pcal Transfer.tla
\`\`\`

The command prints nothing and exits 0. \`Transfer.tla\` now has the translation right after the algorithm comment:

\`\`\`tla
\* BEGIN TRANSLATION
VARIABLES pc, alice, bob, amount

vars == <<alice, bob, amount, pc>>

ProcSet == (1..2)

Init ==
    /\ alice = 10
    /\ bob = 0
    /\ amount = [self \in (1..2) |-> 6]
    /\ pc = [self \in ProcSet |-> "Check"]
\`\`\`

and so on through \`Next\`, \`Spec\` and \`Termination\`, down to \`\* END TRANSLATION\`. Everything outside the two markers is left as you wrote it.

To see the result without touching the file, print it instead:

\`\`\`sh
ttla pcal -stdout Transfer.tla
\`\`\`
`,
    },
    {
      heading: "Check the translation",
      body: md`
The first translation also wrote \`Transfer.cfg\`:

\`\`\`cfg
SPECIFICATION Spec
\`\`\`

Add what you want checked. Definitions placed after the algorithm comment, like \`NoOverdraft\` above, can refer to the algorithm's variables:

\`\`\`cfg
SPECIFICATION Spec
INVARIANT NoOverdraft
\`\`\`

\`\`\`sh
ttla --diff-trace Transfer.tla
\`\`\`

\`\`\`text
Error: Invariant NoOverdraft is violated.
Error: The behavior up to this point is:
State 1: <Initial predicate>
/\ alice = 10
/\ bob = 0
/\ amount = <<6, 6>>
/\ pc = <<"Check", "Check">>

State 2: <Check(1) line 31, col 16 to line 34, col 1 of module Transfer>
pc = <<"Move", "Check">>

State 3: <Check(2) line 31, col 16 to line 34, col 1 of module Transfer>
pc = <<"Move", "Move">>

State 4: <Move(1) line 36, col 15 to line 38, col 1 of module Transfer>
/\ alice = 4
/\ bob = 6
/\ pc = <<"Done", "Move">>

State 5: <Move(2) line 36, col 15 to line 38, col 1 of module Transfer>
/\ alice = -2
/\ bob = 12
/\ pc = <<"Done", "Done">>
13 states generated, 10 distinct states found, 1 states left on queue.
\`\`\`

The action names in the trace are your labels, and the line numbers point into the translated block. The exit code is 12.

> [!NOTE]
> The command-line checker does not translate for you. If the module still has an untranslated algorithm, \`ttla Transfer.tla\` checks whatever TLA+ is in the file, and with no \`.cfg\` it exits 151. Run \`pcal\` first. The browser playground is the one place that translates automatically.
`,
    },
    {
      heading: "Retranslate after an edit",
      body: md`
Edit the algorithm and run the same command again:

\`\`\`sh
ttla pcal Transfer.tla
\`\`\`

The block between the markers is replaced. The existing \`Transfer.cfg\` is never overwritten, so the invariants you added stay.

To stop \`pcal\` from creating a \`.cfg\` at all, pass \`-nocfg\`.
`,
    },
    {
      heading: "Check termination",
      body: md`
The translation defines \`Termination\`, which says every process eventually reaches \`Done\`. Add it as a property:

\`\`\`cfg
SPECIFICATION Spec
PROPERTY Termination
\`\`\`

With the default translation this fails with exit code 13: nothing in \`Spec\` obliges a process to take its next step, so a behaviour that stops early is allowed. Ask for weak fairness in one of two ways.

On the command line:

\`\`\`sh
ttla pcal -fair Transfer.tla
\`\`\`

Or in the algorithm header, which keeps the choice in the file:

\`\`\`tla
(* --fair algorithm Transfer
\`\`\`

Either one adds \`/\ WF_vars(Next)\` to \`Spec\`. \`-noFair\` removes it again.
`,
    },
    {
      heading: "Keep the translation current in CI",
      body: md`
A translation that lags behind the algorithm checks the old design. Fail the build when they differ:

\`\`\`sh
ttla pcal -nocfg specs/Transfer.tla
git diff --exit-code specs/Transfer.tla
\`\`\`

Translating an unchanged algorithm reproduces the same text, so the diff is empty unless someone edited the algorithm without retranslating.
`,
    },
    {
      heading: "Fix a failed translation",
      body: md`
${table(
  ["What you see", "Cause", "Fix"],
  [
    [
      "`Error: PlusCal translation failed: InvalidExpression`, exit 150",
      "The algorithm has a syntax error.",
      "Open the file in an editor with the language server running; it marks the position. See [Set up your editor](/docs/guides/editor-lsp).",
    ],
    [
      "Exit 0, file unchanged",
      "No `--algorithm` or `--fair algorithm` was found in the module.",
      "Check the header is spelled `--algorithm Name` and sits inside a `(* ... *)` comment.",
    ],
    [
      "`ttla Spec.tla` exits 151 right after writing the algorithm",
      "The module was never translated, so there is no `Spec` and no `.cfg`.",
      "Run `ttla pcal Spec.tla`.",
    ],
    [
      "`java -cp tla2tools.jar pcal.trans` through the shim exits 1",
      "The Java shim only stands in for `tlc2.TLC`.",
      "Call `ttla pcal` directly.",
    ],
  ],
)}
`,
    },
  ],
});
