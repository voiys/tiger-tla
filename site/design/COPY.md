# tiger-tla.dev: the words

<!-- The house rules for every string a reader sees or hears on tiger-tla.dev. DESIGN.md "Voice &
     Content Strategy" is the short form; this file is the long one, surface by surface. The strings
     themselves live in code (each surface names its module), so this file holds the rules they
     follow, not copies of them. Lessons have their own rules in design/LEARN.md. -->

## The reader

A backend engineer who can write a little Python and has never opened a TLA+ file. Second reader:
someone who runs TLC and wants to drop the JVM. After the H1 and the lead, both must be able to say
what the tool does and what it hands back. Write so that the first reader knows why they would click
before they know where.

## House rules

- **Bold and plain.** Lead with the confident claim in simple words, then the mechanism. "The
  fastest TLA+ model checker." is the headline; it is allowed in the hero, the title, the meta
  description, the OG card and the benchmark cell, and it always sits within reach of a link to the
  benchmarks. Never "#1 on the Arena" or "ranked first": the Arena does not rank. Say "fastest" in
  the project's voice and point at the Arena's numbers.
- **No numerals as boasts.** On the home page, in the hero, in cards, headings, OG cards and meta
  descriptions: no benchmark numerals, no benchmark run dates, no measured-version notes, no memory
  figures, no per-push timings. On `/docs/explanation/benchmarks` and the reference pages every
  number appears with its date, version and conditions. Figure step counts ("7 steps") and readouts
  are part of a drawing and stay.
- **Never mention** telemetry, network symbols or outbound connections, on any page or agent file.
  A command's own behaviour is documented with the command (the debugger's address and `--stdio`
  in the CLI reference) and nowhere else.
- **Nothing typed that a fact can give.** Every product fact comes from `src/facts.ts` (`FACTS`,
  `fmt`, `CLAIMS`), every trace and count from the real checker (a figure's generated modules). A
  value that is not exported yet is added to facts.ts first; a page never types it.
- **Sentences.** One claim each, under 16 words on average, actor first and result last. No AI
  filler, no hollow adjectives, no exclamation marks, no emoji, never "we" or "our". A question
  only as a heading the cell answers, in the reader's own words.
- **The rule in plain words comes before any code.** Files sit behind tabs; exact names such as
  `Checkout(bob)` and `NoOversell` stay, small and in mono, for readers matching the page to the
  terminal.
- **Capitalisation.** Sentence case for headings, buttons and labels. Label style is uppercase by
  CSS only. An H1 or H2 that is not a full sentence takes no full stop.
- **One counter per figure** ("Start", "Step 3 of 7"), never two that can disagree.
- Every visible string lives in a `copy.ts` module or a figure's `model.ts`, shared by the Worker
  and the app.

## Words used on every page

One word per idea, site-wide. The gloss is written into the first sentence that uses the term on
each page. Labels, titles and table heads are not sentences and are exempt; the first sentence under
them carries the gloss.

| Term | Gloss on first use | Never |
|---|---|---|
| TLA+ | "TLA+, a small language for saying what each part of a system may do in one step" | "formal specification language" |
| spec | "a spec: a short file that lists the steps and the rules" | "formal model", "specification" |
| state | "a state: one snapshot of every variable in the spec" | "configuration" |
| step | plain word; "action" only where the output prints the action's name | "transition" |
| rule | "a rule that must hold in every state (TLA+ calls it an invariant)" | bare "invariant", "safety property" |
| liveness rule | "a rule that says something eventually happens (a liveness rule)" | bare "liveness", "temporal property" |
| limits | "the limits you set, such as two servers and three clock ticks" | bare "bounds", "bounded" |
| model checker | "a model checker: a program that runs a spec through every state it can reach" | "verification engine" |
| fingerprint | "a 128-bit hash of the state, called its fingerprint" | bare "fingerprint" |
| trace | "the trace: the list of steps from the start to the state that breaks the rule" | "counterexample" with no "trace" beside it |
| every order | "every order the steps can happen in" | "interleaving" with no such phrase before it |
| TLC | "TLC, the Java model checker most TLA+ users run" | "the reference checker" |
| PlusCal | "PlusCal, a pseudocode notation that ttla translates to TLA+" | bare "PlusCal" |

The home page and the figures speak to a reader who has met none of this: **app** (not system),
**server** (not node), **ticket** (a numbered turn that expires; not lease, not token), **save**
(not write), **snapshot** (not state), **shopper** and **checkout**, **the file you write** (then
"a spec" once), **rule**, and **examples** (not models: "model" reads as AI). Learn, the docs and
the playground say **state**, which chapter 1 and the docs define; the docs may use the standard
terms after glossing them once per page.

The product is `ttla` in prose and commands. `tiger-tla` is only the wordmark, the package name and
the repository name. TLA+ is set with the raised plus in visible text and plain in titles and
anything an agent reads.

## Shell

Strings: `src/components/shell/nav.ts` and its neighbours.

- Wordmark `tiger-tla`. Nav: Learn, Docs, Playground, Downloads, then Search and GitHub.
- Every landmark has a name: "Main navigation", "Footer navigation", "Docs navigation", "On this
  page". Below 1024 px the nav folds into "Menu", closed by "Close menu".
- Search: the trigger says "Search" with the platform's key hint (`⌘K` on Apple systems, `Ctrl K`
  elsewhere); the dialog's name and placeholder say what it searches; no result is `Nothing matches
  "{query}".`
- The theme toggle is named "Dark theme" and reports pressed or not pressed.
- The skip link says "Skip to content". A route change announces the new page's `<title>` in the
  polite live region. An external link carries a visually hidden " (external)".
- The footer has three groups (the site's pages, the files for agents, the project's links) and one
  line: `tiger-tla {version} · MITNC-1.0`.

### Copy buttons

Strings: `src/components/ui/CopyButton.ts`.

- A command row's button is named "Copy command: {command}"; a code block's, "Copy {filename}".
- Success says "Copied." in the tip and the shared live region.
- Failure selects the text and names the keyboard shortcut for this platform: "Not copied. The text
  is selected: press ⌘C." on Apple systems, "… press Ctrl+C." elsewhere.

## Home

Strings: `src/pages/landing/copy.ts`; the hero's claim, lead and meta description are `CLAIMS` in
src/facts.ts, because the Worker's summaries (/llms.txt, /index.md) say the same.

The page leads with the bug everyone gets (one item left, two shoppers, both charged), then a harder
one, then the search that finds it, then the log check. Nine cells:

1. **Hero.** A label (`TLA+ model checker · {version} · MITNC-1.0`); the H1 is the headline claim, its
   second line "One binary, no Java." at the same size, muted. The lead names the bug, then what you
   write, then what ttla does with it. The primary button opens the playground on that bug; a link
   under it sends doubters to the benchmarks. Then the command, the two files it needs, and a small
   last line for TLC users.
2. **What you write.** The rule, the start, the steps and the limits, each in one plain sentence
   before any file. Then the last step of the real output, with the broken line marked and a note
   that `Error:` is good news here. The files and the full output sit behind tabs.
3. **More bugs.** Four short cards, each a bug in two sentences, the rule's name and its step count,
   each opening in the playground.
4. **A harder one.** The late save, as a question in the reader's words, with Fig 2.
5. **How the search works.** Nearest first, never twice, the way back: three points, then Fig 3.
6. **A real run.** A check that passes says nothing about the code, so record what the app does and
   let ttla find the first line the description does not allow. Fig 4, a real log and the real
   output.
7. **The benchmark** (below).
8. **Other commands and coming from TLC.** The commands nobody needs to start; then: keep your
   specs and your scripts.
9. **Install and the closing block.** The install tabs (below); then the ink block that sends the
   reader to an example that already has a bug in it, ending on what a pass means: inside the limits
   you set, ttla found no way to break the rule.

### Order on a phone

Label, H1, lead, primary button, Fig 1, then the benchmarks link, the command, the two links and the
TLC line: the figure starts on the first or second screen. In cells 2 and 5 the plain points come
before the files and the figure.

### Figures are numbered by their place

A page numbers its figures in reading order and gives each its label: on the home page Fig 1 is
`oversell`, Fig 2 `lease`, Fig 3 `checker`, Fig 4 `oracle`. A figure's own words never contain a
figure number.

### The benchmark

The H2 says, in words, that ttla used the least CPU time. The text says what the TLA⁺ Arena is (an
independent test that runs every checker on the same examples and adds up the processor time) and
that a shorter bar is less time. No numeral is drawn in this cell: the bars are proportional to
`FACTS.arena`, ttla's solid, the others outlined, and the values are visually hidden text in the
table underneath. A small source line, then the Arena's results and "How we benchmark".

## Figure plates

Strings: each figure's `model.ts` (`WORDS`), checked against its canned traces by the figure's
tests. Every plate has a title in Label style, a hint (keyboard and touch), the five stepper buttons,
an optional variant switch, one position counter, a readout, a caption, a legend and an
`aria-label` for the drawing and for the stepper.

- **Buttons** (accessible names): "First step", "Previous step", "Play" / "Pause" / "Replay"
  ("Replay" while the last step shows), "Next step", "Last step". Arrow keys step, Home and End jump
  to the ends, Space plays; the stepper's `aria-label` says so.
- **Step sentences**: one per step, actor first, result last, spoken as "{position}: {sentence}".
  A canned trace speaks its sentences word for word; a live run gets the templates.
- **Captions** say what the reader just watched and how many steps it took; a fixed variant's
  caption says what changed and how the same steps now end.
- **Legends** name each mark by what it means ("a charge for an item that was already sold"), never
  by its colour alone.

### Fig 1 plate: `oversell`

One item, two shoppers. Variants: the earlier count (the bug) and check-and-take in one step (the
fix: Bob sees "Sold out" and pays nothing). The readout names the step's action; on the last step of
the bug it adds `NoOversell broken`. Off the recorded run (the playground can reach these) a
checkout may see nothing left, and says so.

### Fig 2 plate: `lease`

Two servers, one ticket at a time. Variants: save every change (the bug: a frozen server's old save
lands on top of a newer one) and reject older tickets (the fix: storage remembers the highest ticket
saved). The caption ends on "No shorter order breaks the rule." The page adds, small: it is a lock
with a timeout, and the fix is a fencing token.

### Fig 3 plate: `checker`

The search behind the late save, a filing cabinet with one shelf per round. The position reads
"Start", "After n steps", then "Shortest way found"; the readout counts new snapshots and those on
file, and its last two frames say what broke and how many steps lead back to the start. Every number
is the checker's own search statistics.

### Fig 4 plate: oracle

One payment, checked line by line, a tape reader. Variants: a run with two charges (shown first) and
a run with one charge. The position reads "Line n of N". Raised pins are the ways things could be
right now; the clamp is the first line the rules do not allow. With two charges the stepper stops at
the second charge and never reads the last line.

## Install

Strings: `src/pages/downloads/copy.ts`; channels from `FACTS.channels`.

- Tabs built from live channels only, in one order: Homebrew, Shell, PowerShell, npm, Nix, MCP,
  WASM SDK, PyPI. The tab list is named "Install method".
- The visitor's system picks the first tab: macOS gets Homebrew, Windows PowerShell, Linux Shell,
  anything else npm. Without scripting every method is listed. Switching tabs never moves the page.
- Each tab: the command with a copy button and one plain line. Under the tabs, "All downloads" and a
  small line: the command is `ttla`; for your own file, put its name where `Spec.tla` is.

## Downloads

Strings: `src/pages/downloads/copy.ts`; rows from `FACTS.channels`.

H1 and a lead that says every channel gives the same checker, at the current version. First the
same install tabs as the home page, then three ruled groups, in this order: install the command; use
it from code; in CI, editors and agents. Each row is the channel's name, its command with a copy
button, one plain line and a link out. A channel that is not live is not shown. The GitHub Actions
snippet always sets `version:` (the action's own default installs an older release). The last line
asks for a missing channel as an issue.

## Learn index

Strings: `src/pages/learn/copy.ts`.

The title and H1 say there are eight chapters. The lead says what TLA+ is in one sentence, that each
chapter is a small example with a bug in it that you fix and check again, and that the checker runs
in the page with nothing to install. The meta description fits a link preview whole. The chapter
table (No., Chapter, The system that breaks, Minutes, Progress) comes from the chapter data; nothing
in it is typed. Progress follows design/LEARN.md rule 11.

## Docs index

Strings: `src/pages/docs/copy.ts`.

H1 "Documentation." and a lead listing what is there: every flag, exit code and JSON field, plus the
guides. The catalog table's columns are Page, What it covers, Kind. An article has "Copy page as
Markdown" and "View Markdown", a table of contents named "On this page", and "Previous" and "Next".

## Playground

Strings: `src/pages/playground/copy.ts` and `states.ts`.

The toolbar says what each control does: the example picker ("Example: {title}"), "Check" (then
"Stop" while it runs), "Share", "Options". The result pane is always in one named state, each a tag in Label style plus
one or two sentences, so colour is never the only cue:

- not checked yet (what to do, and that the spec leaves the tab only on Share);
- loading (the checker downloads once) and not loaded (the error, the spec still in the editor,
  reload to try again);
- checking, stopped;
- a parse or config error (where, and that nothing was checked);
- passed (the counts, and that this covers the limits in the Config tab and nothing larger);
- violated (the rule, after how many steps, the trace below is the shortest).

Pass and violation each announce one short sentence in the live region. Share says what it does
before it does it: the spec and config are stored on tiger-tla.dev, and anyone with the link can
read them.

## 404

`<title>` "Page not found", H1 "404", one line: There is no page at `{path}`. Three links, no
buttons: Home, Learn, Docs. "Route" is router jargon; never use it.

## Rules for builders

- A terminal block from a real run starts at the `Error:` line: the banner above it prints the
  worker and core count of the machine that made it.
- No log example shows an `"args"` field.
- `--prove` is not demonstrated on the lease or retry specs (it returns UNKNOWN on both).
- The retry trace has the timeout before the first charge; keep that order everywhere.
- In the fixed oversell spec Bob's remembered count stays 1: he is refused because the live stock
  is 0.
