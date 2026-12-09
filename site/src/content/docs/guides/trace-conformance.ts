import { defineDoc, md, table } from "../support.ts";

export const traceConformance = defineDoc({
  quadrant: "guides",
  slug: "trace-conformance",
  title: "Check a real execution against a spec",
  description:
    "Log a running system's state as JSON Lines and validate it against a spec with ttla --trace or conform: divergences, unlogged steps and coverage gates.",
  directAnswer:
    "Log one JSON object per step from the running system, naming the spec variables you can observe, then run `ttla --trace run.ndjson Spec.tla`. Exit code 0 means the recorded execution is a behaviour of the spec. Exit code 20 means it diverged, and the report names the line, the variable and the expected value.",
  keywords: ["trace validation", "conformance", "conform", "ndjson", "json lines", "hidden steps", "coverage", "implementation", "divergence", "exit 20"],
  order: 3,
  relatedPaths: ["/docs/reference/cli", "/docs/tutorials/ci-verification", "/docs/reference/tla-syntax"],
  sections: [
    {
      heading: "Record the trace",
      body: md`
Write one JSON object per line. Each line is the state after one step; the first line is the initial state. Wrap the variables in \`"state"\` and, when you know it, name the spec action that ran in \`"action"\`:

\`\`\`ndjson
{"state": {"x": 0, "y": 0}}
{"action": "IncX", "state": {"x": 1, "y": 0}}
{"action": "IncY", "state": {"x": 1, "y": 1}}
{"action": "IncX", "state": {"x": 2, "y": 1}}
\`\`\`

The examples on this page use this spec:

\`\`\`tla
---- MODULE Counter ----
EXTENDS Naturals

VARIABLES x, y

Init == x = 0 /\ y = 0

IncX == x < 3 /\ x' = x + 1 /\ UNCHANGED y
IncY == y < 2 /\ y' = y + 1 /\ UNCHANGED x
Reset == x = 3 /\ x' = 0 /\ y' = 0

Next == IncX \/ IncY \/ Reset

Bounded == x <= 3 /\ y <= 2
====
\`\`\`

Map your values to JSON like this:

${table(
  ["TLA+ value", "JSON"],
  [
    ["Boolean, integer, string", "`true`, `3`, `\"idle\"`"],
    ["Model value `n1`", "`\"n1\"`, or `{\"$model\": \"n1\"}` with `--trace`"],
    ["Sequence `<<1, 2>>`", "`[1, 2]`"],
    ["Set `{1, 2}`", "`[1, 2]` (order ignored), or `{\"$set\": [1, 2]}` with `--trace`"],
    ["Record `[a |-> 1]`", "`{\"a\": 1}`"],
    ["Function with string or model-value keys", "`{\"n1\": \"idle\", \"n2\": \"busy\"}`"],
    ["Function with integer keys", "`{\"1\": 10, \"2\": 20}`, or `{\"$fcn\": [[1, 10], [2, 20]]}` with `--trace`"],
  ],
)}

Leave out any variable the implementation cannot observe; it is unconstrained on that line. Inside a record, add the key \`"..."\` to leave the remaining fields unconstrained: \`{"a": 1, "...": true}\`.
`,
    },
    {
      heading: "Validate it",
      body: md`
\`\`\`sh
ttla --trace run.ndjson Counter.tla
\`\`\`

\`\`\`text
Trace validation: ok (exit 0)
Lines: 4, matched: 4, hidden steps: 0, stutters: 0
Covered actions: IncX, IncY
Missing actions: Reset
Covered fields: x, y
Matched prefix:
State 1: <Initial predicate> [line 1]
  /\ x = 0
  /\ y = 0
State 2: <IncX> [line 2]
  /\ x = 1
State 3: <IncY> [line 3]
  /\ y = 1
State 4: <IncX> [line 4]
  /\ x = 2
\`\`\`

The spec's \`.cfg\` is read as for a normal check, so constants and \`INVARIANT\` entries apply to the matched states. Pass \`-\` instead of a file name to read the trace from stdin:

\`\`\`sh
./my-service --emit-trace | ttla --trace - Counter.tla
\`\`\`
`,
    },
    {
      heading: "Read a divergence",
      body: md`
A trace whose third line jumps \`x\` from 1 to 3 fails with exit code 20:

\`\`\`text
Trace validation: diverged (exit 20)
Lines: 3, matched: 2, hidden steps: 0, stutters: 0
Diverged at line: 3
Message: Trace diverged at line 3: no transition via action 'IncX' matched (2 candidate actions enabled, max_hidden_steps=0).
Variable diffs:
  - x: expected 2, observed 3
Candidate actions: IncX, IncY
\`\`\`

Work from the bottom up: \`Candidate actions\` are the steps the spec allowed from the last matched state, and \`Variable diffs\` is the closest one compared with what you logged. Either the implementation did something the spec forbids, or the log is missing steps.
`,
    },
    {
      heading: "Allow steps the log does not show",
      body: md`
When the system takes spec steps that it does not log, tell the validator how many may sit between two lines:

\`\`\`ndjson
{"x": 0, "y": 0}
{"x": 3, "y": 0}
\`\`\`

\`\`\`sh
ttla --trace gap.ndjson --max-hidden-steps 3 Counter.tla
\`\`\`

\`\`\`text
Trace validation: ok (exit 0)
Lines: 2, matched: 2, hidden steps: 2, stutters: 0
Matched prefix:
State 1: <Initial predicate> [line 1]
  /\ x = 0
  /\ y = 0
State 2: <IncX> [hidden]
  /\ x = 1
State 3: <IncX> [hidden]
  /\ x = 2
State 4: <IncX> [line 2]
  /\ x = 3
\`\`\`

Keep the number as small as the logging allows. A large budget lets the validator explain almost any jump. The maximum is 1024.
`,
    },
    {
      heading: "Gate on coverage",
      body: md`
A trace that matches but only exercises one action proves little. Three flags turn weak traces into exit code 23:

${table(
  ["Flag", "Fails when"],
  [
    ["`--require-all-actions`", "some action of `Next` never ran in the trace"],
    ["`--require-all-fields`", "some spec variable was never observed on any line"],
    ["`--max-stutters N`", "more than N lines repeat the previous state"],
  ],
)}

\`\`\`sh
ttla --trace run.ndjson --require-all-actions Counter.tla
\`\`\`

\`\`\`text
Trace validation: coverage_failed (exit 23)
Lines: 4, matched: 4, hidden steps: 0, stutters: 0
Message: Action coverage gate failed: 1 spec action(s) not exercised (e.g. 'Reset').
\`\`\`
`,
    },
    {
      heading: "Use conform when the log is ambiguous",
      body: md`
\`ttla conform\` answers the same question a different way: it keeps every spec state consistent with the trace so far instead of one path. Reach for it when observations are partial enough that several states fit.

\`\`\`sh
ttla conform Counter.tla run.ndjson
\`\`\`

It prints nothing and exits 0 when the trace conforms. On a mismatch it exits 20 and shows what the spec allowed:

\`\`\`text
No step from the 1 spec state(s) consistent with the trace up to line 2 matches the observation at line 3: {"action": "IncX", "state": {"x": 3, "y": 0}}
The spec allows 2 step(s) from there; the first ones:
  - IncX: x = 2 (observed 3)
\`\`\`

How the two differ:

${table(
  ["", "`--trace`", "`conform`"],
  [
    ["Argument order", "`--trace TRACE SPEC`", "`conform SPEC TRACE`"],
    ["Input", "JSON Lines, or `-` for stdin", "JSON Lines, or one JSON array"],
    ["Unlogged steps", "`--max-hidden-steps N`", "not supported"],
    ["Repeated state", "allowed, counted as a stutter", "exit 20 unless `-stutter`"],
    ["Every variable required", "`--require-all-fields` (whole trace)", "`-strict` (every line)"],
    ["Coverage gates", "yes, exit 23", "no"],
    ["State-set limit", "none", "`-limit N`, default 100,000, exit 22"],
    ["Typed values (`$set`, `$model`, `$fcn`)", "yes", "no"],
  ],
)}

> [!NOTE]
> With \`conform\`, use one line shape for the whole file. As soon as any line has \`"action"\` or \`"state"\`, a line with neither key is skipped, so a bare first line such as \`{"x": 0, "y": 0}\` would not be checked.
`,
    },
    {
      heading: "Wire it into CI",
      body: md`
Both commands take \`-json\` and set the exit code, so a pipeline can branch without parsing text:

\`\`\`sh
ttla --trace run.ndjson --require-all-actions -json Counter.tla > trace.json
\`\`\`

${table(
  ["Exit code", "Meaning", "Usual action"],
  [
    ["0", "the trace is a behaviour of the spec", "pass"],
    ["12", "an `INVARIANT` fails on the matched states", "fail: real bug"],
    ["20", "the trace diverged from the spec", "fail: bug, or the spec is out of date"],
    ["21", "the trace file is missing or malformed", "fail: fix the logger"],
    ["22", "`conform` only: too many candidate states", "log more variables, or raise `-limit`"],
    ["23", "`--trace` only: a coverage gate failed", "fail: the test did not exercise enough"],
  ],
  ["right"],
)}

The JSON fields of both commands are listed in the [CLI reference](/docs/reference/cli#json-output).
`,
    },
  ],
});
