import { FACTS } from "../facts.ts";
import { defineDoc, md } from "../support.ts";

export const ciVerification = defineDoc({
  quadrant: "tutorials",
  slug: "ci-verification",
  title: "Verify specs in CI with GitHub Actions",
  description:
    "Build a GitHub Actions workflow step by step: check a spec on every push, fail the build on a violation, report with -json and reuse work with --cache.",
  directAnswer:
    `In this tutorial you add a GitHub Actions workflow that runs tiger-tla on every push using the ${FACTS.install.action} action. You watch a violation turn the build red through exit code 12, then switch to -json for a one-line job summary and add --cache so unchanged specs finish without re-exploring.`,
  keywords: ["tutorial", "ci", "github actions", "workflow", "json", "cache", "exit code", "jq", "pull request"],
  order: 2,
  relatedPaths: ["/docs/tutorials/first-spec", "/docs/reference/cli", "/docs/guides/migrate-from-tlc", "/docs/guides/large-state-spaces"],
  sections: [
    {
      heading: "Before you start",
      body: md`
You need a GitHub repository and the two files from [Your first spec](/docs/tutorials/first-spec): the fixed \`LostUpdate.tla\` and \`LostUpdate.cfg\`.

Put them in a \`specs/\` folder at the root of the repository:

\`\`\`text
specs/LostUpdate.tla
specs/LostUpdate.cfg
\`\`\`
`,
    },
    {
      heading: "1. Add the workflow",
      body: md`
Create \`.github/workflows/tla.yml\`:

\`\`\`yaml
name: TLA+
on: [push, pull_request]

jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: ${FACTS.install.action}
        with:
          version: ${FACTS.release}
          spec: specs/LostUpdate.tla
          args: -workers auto --diff-trace
\`\`\`

The action downloads the release binary, verifies its SHA-256 checksum, puts \`tiger-tla\` on the \`PATH\`, and runs it on \`spec\` with \`args\`. It finds \`specs/LostUpdate.cfg\` by itself because it sits next to the spec.

Commit and push. Open the **Actions** tab: the \`check\` job is green, and its log ends with

\`\`\`text
15 states generated, 13 distinct states found, 0 states left on queue.
\`\`\`
`,
    },
    {
      heading: "2. Break it on purpose",
      body: md`
A check that cannot fail proves nothing, so make it fail once. On a branch, put the bug back in \`Write(w)\`:

\`\`\`tla
  /\ counter' = local[w] + 1
\`\`\`

Push the branch. The job turns red. The log shows the five-state counterexample and ends with

\`\`\`text
Error: Process completed with exit code 12.
\`\`\`

You did not write any pass/fail logic. tiger-tla exits 0 when everything holds and non-zero otherwise, and a non-zero exit fails the step. Restore the fix before you continue.
`,
    },
    {
      heading: "3. Report with -json",
      body: md`
Now make the result readable without opening the log. Replace the \`steps\` with an install-only use of the action (no \`spec\`) followed by your own run step:

\`\`\`yaml
    steps:
      - uses: actions/checkout@v7
      - uses: ${FACTS.install.action}
        with:
          version: ${FACTS.release}
      - name: Check LostUpdate
        run: |
          code=0
          ttla -workers auto -json specs/LostUpdate.tla > result.json || code=$?
          jq -r '"LostUpdate: \(.status), \(.distinct) distinct states, depth \(.depth)"' result.json >> "$GITHUB_STEP_SUMMARY"
          exit "$code"
\`\`\`

\`-json\` prints one JSON object and nothing else. For the fixed spec, \`result.json\` holds:

\`\`\`json
{"status":"ok","generated":15,"distinct":13,"queue":0,"depth":5,"init_generated":1,"init_distinct":1,"outdegree":{"min":0,"avg":1,"p95":2,"max":2}}
\`\`\`

Push. The run's summary page now shows:

\`\`\`text
LostUpdate: ok, 13 distinct states, depth 5
\`\`\`

The \`|| code=$?\` and \`exit "$code"\` pair keeps the real exit code, so the step still fails on a violation, after the summary line is written.
`,
    },
    {
      heading: "4. Reuse work with --cache",
      body: md`
Add \`--cache\` to the command and keep the cache directory between runs:

\`\`\`yaml
      - uses: actions/cache@v6
        with:
          path: .tgr_cache
          key: tgr-\${{ hashFiles('specs/**') }}
          restore-keys: tgr-
      - name: Check LostUpdate
        run: |
          code=0
          ttla -workers auto -json --cache specs/LostUpdate.tla > result.json || code=$?
          jq -r '"LostUpdate: \(.status), \(.distinct) distinct states, depth \(.depth)"' result.json >> "$GITHUB_STEP_SUMMARY"
          exit "$code"
\`\`\`

Put the \`actions/cache\` step before the check step. Push twice.

On the first push tiger-tla explores the state space and writes two files into \`.tgr_cache\`. On the second push nothing in \`specs/\` changed, so the stored result comes back without a search. If you later edit only an invariant, the stored state space is reused and just the new invariant is evaluated.

One thing to know when you read the JSON from a cached run: the \`outdegree\` numbers are reported as 0. The counts and the verdict are the real ones.
`,
    },
    {
      heading: "What you built",
      body: md`
Every push and pull request now model-checks your spec, a violation blocks the merge with the counterexample in the log, and the summary page shows the state count.

Next steps:

- Check several specs: repeat the run step, or loop over \`specs/*.tla\` in one step.
- Look up every field of the JSON object and every exit code: [CLI reference](/docs/reference/cli).
- Replacing an existing Java TLC job instead: [Migrate from Java TLC](/docs/guides/migrate-from-tlc).
`,
    },
  ],
});
