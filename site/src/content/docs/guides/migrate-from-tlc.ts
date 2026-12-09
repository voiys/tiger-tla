import { FACTS } from "../facts.ts";
import { defineDoc, md, table } from "../support.ts";

export const migrateFromTlc = defineDoc({
  quadrant: "guides",
  slug: "migrate-from-tlc",
  title: "Migrate from Java TLC",
  description:
    "Replace java -cp tla2tools.jar tlc2.TLC with ttla: swap the command or keep scripts unchanged through the java shim, and fix the few options that differ.",
  directAnswer:
    "To move from Java TLC to tiger-tla, replace `java -cp tla2tools.jar tlc2.TLC` with `ttla` and keep every `.tla` file, `.cfg` file, flag and exit code as it is. Scripts you cannot edit keep working through the shim: put `ttla` in front of the old command, or install it under the name `java`.",
  keywords: ["migrate", "java", "tlc", "tla2tools.jar", "tlc2.TLC", "shim", "drop-in", "classpath", "difftrace", "toolbox"],
  order: 1,
  relatedPaths: ["/docs/reference/cli", "/docs/tutorials/ci-verification", "/docs/guides/pluscal", "/docs/explanation/benchmarks"],
  sections: [
    {
      heading: "Swap the command",
      body: md`
Remove the JVM part of the command line and keep the rest.

\`\`\`sh
# before
java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC -workers auto -config MC.cfg Spec.tla

# after
ttla -workers auto -config MC.cfg Spec.tla
\`\`\`

The spec, the \`.cfg\` file and the TLC options are read as TLC reads them. JVM tuning flags (\`-Xmx\`, \`-XX:...\`) have no counterpart; delete them.
`,
    },
    {
      heading: "Keep scripts you cannot edit",
      body: md`
When the command line lives in a Makefile, an editor plugin or a third-party tool, use the shim instead of editing it.

**Prefix the old command with \`ttla\`:**

\`\`\`sh
ttla java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC -workers auto Spec.tla
\`\`\`

**Or install the binary under the name \`java\`**, ahead of the real one on \`PATH\`:

\`\`\`sh
mkdir -p ~/.local/tlc-shim
ln -s "$(command -v ttla)" ~/.local/tlc-shim/java
PATH="$HOME/.local/tlc-shim:$PATH" make check
\`\`\`

In both forms the shim skips JVM options and the value after \`-cp\`, \`-classpath\` or \`--class-path\`, then runs everything after \`tlc2.TLC\` as a normal check. \`tla2tools.jar\` does not need to exist.

The shim handles the main class \`tlc2.TLC\` only:

${table(
  ["Old command", "Result", "Use instead"],
  [
    ["`java -cp tla2tools.jar tlc2.TLC ...`", "runs the check", ""],
    ["`java -jar tla2tools.jar ...`", "exit 1, `unsupported main class`", "`ttla ...`"],
    ["`java -cp tla2tools.jar pcal.trans Spec.tla`", "exit 1, `unsupported main class pcal.trans`", "`ttla pcal Spec.tla`"],
    ["`java -cp tla2tools.jar tla2sany.SANY Spec.tla`", "exit 1, `unsupported main class tla2sany.SANY`", "`ttla Spec.tla` (parse errors exit 150)"],
  ],
)}

> [!WARNING]
> A \`java\` symlink on \`PATH\` shadows the real JVM for every program started from that shell. Scope it to the one command, as in the \`PATH=... make check\` line above.
`,
    },
    {
      heading: "Change the options that differ",
      body: md`
Most TLC options are accepted as they are. An option tiger-tla does not know stops the run with exit code 1 and \`Error: unsupported option ...\`, so nothing is silently ignored. These are the ones to change:

${table(
  ["TLC option", "What to do"],
  [
    ["`-difftrace`", "Rename to `--diff-trace`."],
    ["`-modelcheck`", "Delete it. Exhaustive checking is the default."],
    ["`-generateSpecTE`, `-noTE`, `-teSpecOutDir DIR`", "Delete them. No trace-explorer spec is generated. `-noGenerateSpecTE` is accepted."],
    ["`-dumpTrace FORMAT FILE`", "Delete it. For machine-readable results use `-json`; for the full graph use `-dump dot FILE`."],
    ["`-postCondition Op`", "Move it into the `.cfg` as `POSTCONDITION Op`."],
    ["`-userFile FILE`, `-debug`, `-debugger`", "Delete them."],
  ],
)}

Accepted with no effect, so they can stay: \`-cleanup\`, \`-noGenerateSpecTE\`, \`-gzip\`, \`-view\`, \`-maxSetSize N\`, \`-fp N\`, \`-fpbits N\`, \`-coverage N\`, \`-lncheck S\`.

Accepted with their TLC meaning: \`-config\`, \`-workers\`, \`-deadlock\`, \`-simulate\`, \`-depth\`, \`-seed\`, \`-aril\`, \`-dfid\`, \`-dump\`, \`-tool\`, \`-terse\`, \`-nowarning\`, \`-continue\`, \`-metadir\`, \`-checkpoint\`, \`-recover\`, \`-fpmem\`.
`,
    },
    {
      heading: "Drop the extra jars",
      body: md`
If the classpath also carried \`CommunityModules-deps.jar\` or the TLAPS library, remove them. The CommunityModules and \`TLAPS\` are built into the binary and resolve from \`EXTENDS\` with no path set.

For your own shared modules, keep passing the directory the way TLC takes it:

\`\`\`sh
ttla -DTLA-Library=./modules:./vendor Spec.tla
\`\`\`

The \`TLA_LIBRARY\` environment variable works too. Separate directories with \`:\` (\`;\` on Windows).
`,
    },
    {
      heading: "Update CI",
      body: md`
Replace the Java setup and the jar download with the action:

\`\`\`yaml
# before
- uses: actions/setup-java@v6
  with: { distribution: temurin, java-version: 21 }
- run: curl -fsSLO https://github.com/tlaplus/tlaplus/releases/latest/download/tla2tools.jar
- run: java -cp tla2tools.jar tlc2.TLC -workers auto specs/Spec.tla

# after
- uses: ${FACTS.install.action}
  with:
    version: ${FACTS.release}
    spec: specs/Spec.tla
    args: -workers auto
\`\`\`

Steps that branch on TLC's exit status need no change: 0, 10, 11, 12, 13, 150, 151 and 255 mean the same thing.
`,
    },
    {
      heading: "Confirm the result matches",
      body: md`
Run one spec with both tools and compare the summary line. The distinct-state count and the verdict are the two numbers to match:

\`\`\`text
41554 states generated, 6561 distinct states found, 0 states left on queue.
\`\`\`

Tools that parse TLC's output keep working: the text format is TLC's, the banner starts with \`TLC2 Version 2.19\`, and \`-tool\` adds the \`@!@!@STARTMSG\` / \`@!@!@ENDMSG\` framing the Toolbox and editor extensions read.

To cross-check tiger-tla against itself, run both of its state-storage tiers and let it report any disagreement:

\`\`\`sh
ttla --tier compare Spec.tla
\`\`\`
`,
    },
  ],
});
