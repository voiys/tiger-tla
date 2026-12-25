/**
 * Guard for src/facts.ts, the one place a product fact may be typed
 * (DESIGN.md §6). Three jobs:
 *
 * 1. No drift in the source: every FACTS leaf, every fmt output, every CLAIMS
 *    sentence and a fixed STALE list become needles; any line under src/,
 *    index.html or scripts/ that contains one fails, unless the line ends
 *    with `// facts-allow: <reason>`. PENDING is empty, and a test keeps it empty.
 * 2. No drift from the product: FACTS is cross-checked against the repo's own
 *    sources (../src/main.zig, ../build.zig.zon, ../mise.toml, ../README.md,
 *    ../BENCHMARKS.md, ../src/mcp.zig, ../src/dap.zig, ../LICENSE).
 * 3. Nothing stale is served: the Worker's home HTML, /index.md, /llms.txt,
 *    /llms-full.txt, /skill.md and every OG card are rendered through the real
 *    modules and checked.
 */
import { describe, expect, mock, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { CLAIMS, FACTS, fmt, GITHUB_REPO_URL, SITE_VERSION } from "../src/facts.ts";
import * as contracts from "../src/contracts.ts";
import { LEARN_CHAPTER_SLUGS, SHELL_MARKERS, type EdgeContext, type WorkerEnv } from "../src/contracts.ts";
import { SKILL_MD, buildLlmsFullTxt, buildLlmsTxt } from "../src/content/agent/index.ts";
import { parsePresetCatalog } from "../src/content/agent/presets.ts";
import { DOCS_CATALOG } from "../src/content/docs/index.ts";
import { handleMarkdownRoute } from "../src/server/markdown.ts";
import { injectEdgeMeta, resolveRouteMeta } from "../src/server/seo.ts";

const SITE = join(import.meta.dir, "..");
const REPO = join(SITE, "..");
const repoFile = (path: string): string => readFileSync(join(REPO, path), "utf8");

// ============================================================================
// Needles
// ============================================================================

interface Needle {
  readonly text: string;
  readonly from: string;
  readonly pattern: RegExp;
}

const escapeRe = (text: string): string => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/**
 * A needle that starts or ends with a digit must not touch another digit, so
 * `83.7` does not match `183.7` and `0.12.1` does not match `10.12.1` or `0.12.10`.
 */
const needle = (text: string, from: string, flags = ""): Needle => {
  const head = /^\d/.test(text) ? "(?<![\\d.,])" : "";
  const tail = /\d$/.test(text) ? "(?!\\d|[.,]\\d)" : "";
  return { text, from, pattern: new RegExp(`${head}${escapeRe(text)}${tail}`, flags) };
};

/**
 * Old or false claims that must never be typed again.
 * `v0.10.1` and the self-run numbers live only in FACTS.history.
 */
const STALE: ReadonlyArray<string> = [
  // The old geomean with its sign: a bare 27.5 is also a coordinate in figure geometry.
  "27.5×",
  "51.2 ms",
  "3.46 s",
  "3,463.7",
  "v0.10.1",
  "tlaplus-leaderboard",
  "7 open",
  "#1 in CPU",
  "Ranks #1",
  "ranked #1",
  "zero network symbols",
  "nm -u",
  "fonts.googleapis.com",
  "fonts.gstatic.com",
  // design/COPY.md "House rules": nothing about telemetry, network symbols or outbound connections, anywhere.
  "zero network",
  "otool",
  "telemetry",
  "outbound connection",
  "phone home",
  "phones home",
  "phone-home",
];
/** The STALE needles that describe history; only FACTS.history may produce them. */
const HISTORY_STALE: ReadonlySet<string> = new Set(["27.5×", "51.2 ms", "3.46 s", "3,463.7", "v0.10.1"]);

/**
 * FACTS leaves that are names or labels, not facts: typing "Zig", "TLC",
 * "tiger-tla" or "C11" elsewhere is fine. Every other leaf is a needle.
 */
const NOT_A_NEEDLE: ReadonlyArray<RegExp> = [
  /^binary$/,
  /^license$/,
  /^sdk\.cliNpmPackage$/,
  // An import specifier or a mention of the package is not a claim; the install command (install.npmSdk) stays a needle.
  /^sdk\.npmPackage$/,
  /^sdk\.languages\.\d+$/,
  /^sdk\.ffiRecipes\.\d+$/,
  /^arena\.checkers\.\d+\.(id|name)$/,
  /^mcp\.toolNames\.\d+$/,
  /^platforms\.jit\.\d+$/,
  /^platforms\.releases\.\d+\.label$/,
  // Generic on their own; matched in context instead (see CONTEXT_NEEDLES).
  /^debugger\.host$/,
  /^lspVersion$/,
  // A channel's words are copy, not facts: names, notes, groups, systems, link and tab labels,
  // snippet titles. Its commands, snippet and external URLs stay needles.
  /^channels\.\d+\.(id|label|group|status|note)$/,
  /^channels\.\d+\.os\.\d+$/,
  /^channels\.\d+\.links\.\d+\.label$/,
  /^channels\.\d+\.tab\.(label|note)$/,
  /^channels\.\d+\.snippet\.(title|lang)$/,
  /^platforms\.libraryArchives\.\d+\.label$/,
];

/**
 * Channel leaves that are needles by path but not by value: a link to one of this site's own pages
 * ("/docs/guides/editor-lsp") and a bare subcommand ("ttla lsp") are written all over the docs.
 */
const notAFactValue = (path: string, value: string | number): boolean =>
  (/^channels\.\d+\.links\.\d+\.url$/.test(path) && String(value).startsWith("/")) ||
  (/^channels\.\d+\.commands\.\d+$/.test(path) && String(value).startsWith(`${FACTS.binary} `));

/** Leaves that are only distinctive with their context. */
const CONTEXT_NEEDLES: ReadonlyArray<readonly [string, string]> = [
  [`LSP ${FACTS.lspVersion}`, "FACTS.lspVersion"],
  [fmt.debuggerAddress(), "FACTS.debugger"],
];

const leaves = (value: unknown, path: string, out: Array<readonly [string, string | number]>): void => {
  if (typeof value === "string" || typeof value === "number") {
    out.push([path, value]);
    return;
  }
  if (Array.isArray(value)) {
    value.forEach((item, index) => leaves(item, `${path}.${index}`, out));
    return;
  }
  if (typeof value === "object" && value !== null) {
    for (const [key, item] of Object.entries(value)) leaves(item, path === "" ? key : `${path}.${key}`, out);
  }
};

const FACT_LEAVES: ReadonlyArray<readonly [string, string | number]> = (() => {
  const out: Array<readonly [string, string | number]> = [];
  leaves(FACTS, "", out);
  return out;
})();

/**
 * Numbers: decimals, and integers >= 1000 that are not round thousands, in raw
 * and en-US forms. Small integers (7, 10, 154) and round counts (10,000) are
 * too common to be needles.
 */
const numberForms = (n: number): ReadonlyArray<string> => {
  if (Number.isInteger(n) && (Math.abs(n) < 1000 || n % 1000 === 0)) return [];
  return [...new Set([String(n), n.toLocaleString("en-US", { maximumFractionDigits: 6 })])];
};

/** Strings shorter than 5 characters ("MIT", "3.17" aside) are too generic to match. */
const stringNeedle = (text: string): boolean => text.length >= 5 || /^\d+\.\d+$/.test(text);

/** Multi-line outputs (the Action snippet) contribute their distinctive lines. */
const outputLines = (text: string): ReadonlyArray<string> =>
  text.includes("\n") ? text.split("\n").map((line) => line.trim()).filter((line) => line.length >= 16) : [text];

/** The unit a FACTS.history number is written with, from its leaf name. */
const historyUnit = (path: string): string | undefined => {
  const leaf = path.slice(path.lastIndexOf(".") + 1);
  if (/Ms$|^ms$/.test(leaf)) return " ms";
  if (/RamMb$|Mb$/.test(leaf)) return " MB";
  if (/Gb$/.test(leaf)) return " GB";
  if (/Seconds$/.test(leaf)) return " s";
  if (/Minutes$/.test(leaf)) return " min";
  if (/PerTrace$/.test(leaf)) return " µs";
  if (/VsTlc$/.test(leaf)) return "×";
  return undefined;
};

const buildNeedles = (): ReadonlyArray<Needle> => {
  const out = new Map<string, Needle>();
  const add = (text: string, from: string, flags = ""): void => {
    if (!out.has(text)) out.set(text, needle(text, from, flags));
  };
  for (const [path, value] of FACT_LEAVES) {
    if (NOT_A_NEEDLE.some((re) => re.test(path)) || notAFactValue(path, value)) continue;
    // History numbers match only with their unit ("17.2 MB", "27.5×"): bare, they collide with figure geometry.
    const unit = path.startsWith("history.") ? historyUnit(path) : undefined;
    if (typeof value === "number" && unit !== undefined) {
      for (const form of new Set([String(value), value.toLocaleString("en-US", { maximumFractionDigits: 6 })])) add(`${form}${unit}`, `FACTS.${path}`);
      continue;
    }
    // Percentages match with their sign, so 99.5 % does not flag a 99.5 ms timing.
    if (typeof value === "number" && /Percent$/.test(path)) {
      if (!Number.isInteger(value)) add(`${value}%`, `FACTS.${path}`);
    }
    else if (typeof value === "number") for (const form of numberForms(value)) add(form, `FACTS.${path}`);
    else if (stringNeedle(value)) add(value, `FACTS.${path}`);
  }
  const fmtOutputs: Array<readonly [string, string]> = [
    ["fmt.version()", fmt.version()],
    ["fmt.arenaMeasuredVersion()", fmt.arenaMeasuredVersion()],
    ["fmt.arenaDate()", fmt.arenaDate()],
    ["fmt.arenaTimesLessCpuThanTlc()", fmt.arenaTimesLessCpuThanTlc()],
    ["fmt.arenaAgreement()", fmt.arenaAgreement()],
    ["fmt.traceSessionPush()", fmt.traceSessionPush()],
    ["fmt.sdkLanguages()", fmt.sdkLanguages()],
    ["fmt.jitPlatforms()", fmt.jitPlatforms()],
    ["fmt.debuggerAddress()", fmt.debuggerAddress()],
    ["fmt.actionSnippet()", fmt.actionSnippet()],
    ["fmt.fuzztlaLine()", fmt.fuzztlaLine()],
    ...FACTS.arena.checkers.flatMap((checker) => [
      [`fmt.arenaCpu(${checker.id})`, fmt.arenaCpu(checker.id)] as const,
      [`fmt.arenaSolved(${checker.id})`, fmt.arenaSolved(checker.id)] as const,
    ]),
    ...fmt
      .installers()
      .filter((installer) => !installer.command.startsWith(`${FACTS.binary} `))
      .map((installer) => [`fmt.installers().${installer.id}`, installer.command] as const),
    ...Object.entries(CLAIMS).map(([key, sentence]) => [`CLAIMS.${key}`, sentence] as const),
  ];
  for (const [from, text] of fmtOutputs) for (const line of outputLines(text)) if (stringNeedle(line)) add(line, from);
  for (const [text, from] of CONTEXT_NEEDLES) add(text, from);
  for (const text of STALE) add(text, "STALE", /[a-z]/i.test(text) ? "i" : "");
  return [...out.values()];
};

const NEEDLES = buildNeedles();

// ============================================================================
// Source walk
// ============================================================================

/** Paths are relative to site/. */
const SCAN_GLOBS = ["src/**/*.ts", "src/**/*.css", "index.html", "scripts/*.ts"] as const;

const skipped = (path: string): boolean =>
  path === "src/facts.ts" ||
  // The site's identity, apart from src/facts.ts so the shell carries only it; src/facts.ts re-exports it.
  path === "src/facts/identity.ts" ||
  path.endsWith(".test.ts") ||
  path.startsWith("test/") ||
  path.endsWith(".gen.ts") ||
  path.endsWith(".art.ts") ||
  /^src\/figures\/(.*\/)?spec\//.test(path);

/**
 * Files allowed to type facts while their owners migrate them to src/facts.ts. Empty: every file
 * has been migrated, and the test below keeps it that way. Do not add to it; end a true exception's
 * line with `// facts-allow: <reason>` instead.
 */
const PENDING: ReadonlyArray<string> = [];

const pendingGlobs = PENDING.map((pattern) => new Bun.Glob(pattern));
const isPending = (path: string): boolean => pendingGlobs.some((glob) => glob.match(path));

/** `// facts-allow: <reason>` (or the CSS/HTML comment forms) at the end of a line, with a non-empty reason. */
const ALLOW = /(?:\/\/|\/\*|<!--)\s*facts-allow:\s*\S.*$/;

interface Violation {
  readonly file: string;
  readonly line: number;
  readonly needle: string;
  readonly from: string;
}

const scanFiles = (): ReadonlyArray<string> => {
  const files = new Set<string>();
  for (const pattern of SCAN_GLOBS) {
    for (const file of new Bun.Glob(pattern).scanSync({ cwd: SITE, dot: false })) {
      const path = file.split("\\").join("/");
      if (!skipped(path)) files.add(path);
    }
  }
  return [...files].sort();
};

/** Numbers in stylesheets are design values; only strings and STALE text are matched there. */
const needlesFor = (path: string): ReadonlyArray<Needle> =>
  path.endsWith(".css") ? NEEDLES.filter((n) => !/^\d[\d.,]*$/.test(n.text)) : NEEDLES;

const scan = (): ReadonlyArray<Violation> => {
  const out: Violation[] = [];
  for (const file of scanFiles()) {
    const lines = readFileSync(join(SITE, file), "utf8").split("\n");
    const candidates = needlesFor(file);
    lines.forEach((text, index) => {
      if (ALLOW.test(text)) return;
      const hit = candidates.find((n) => n.pattern.test(text));
      if (hit !== undefined) out.push({ file, line: index + 1, needle: hit.text, from: hit.from });
    });
  }
  return out;
};

describe("facts guard: no fact typed outside src/facts.ts", () => {
  const violations = scan();

  test("needles are precise: no bare small integers, every STALE entry present", () => {
    expect(NEEDLES.length).toBeGreaterThan(50);
    for (const n of NEEDLES) expect({ needle: n.text, ok: !/^\d{1,3}$/.test(n.text) }).toEqual({ needle: n.text, ok: true });
    for (const text of STALE) expect(NEEDLES.some((n) => n.text === text)).toBe(true);
    const find = (text: string): Needle | undefined => NEEDLES.find((n) => n.text === text);
    // Boundaries: 83.7 is not 183.7; 0.16.0 is not 10.16.0 or 0.16.00.
    expect(find("83.7")?.pattern.test("183.7 s")).toBe(false);
    expect(find("83.7")?.pattern.test("used 83.7 s")).toBe(true);
    expect(find("0.16.0")?.pattern.test("v10.16.0")).toBe(false);
    expect(find("0.16.0")?.pattern.test("0.16.00")).toBe(false);
    expect(find("0.16.0")?.pattern.test("ttla v0.16.0")).toBe(true);
    expect(find("2,379.1")?.pattern.test("2,379.1 s")).toBe(true);
    expect(find("2379.1")?.pattern.test("cpu 2379.1")).toBe(true);
    expect(find("158/158")).toBeDefined();
  });

  test("v0.10.1 and the self-run numbers live only under FACTS.history", () => {
    for (const [path, value] of FACT_LEAVES) {
      const text = String(value);
      if (text.includes("0.10.1") || ["27.5", "51.2", "3.46", "3463.7"].includes(text)) {
        expect({ path, underHistory: path.startsWith("history.") }).toEqual({ path, underHistory: true });
      }
    }
  });

  test("no file outside PENDING types a fact (end the line with `// facts-allow: <reason>` for a true exception)", () => {
    const failing = violations.filter((v) => !isPending(v.file));
    if (failing.length > 0) {
      console.error(
        `facts guard: ${failing.length} fact literal(s) outside src/facts.ts:\n${failing
          .map((v) => `  ${v.file}:${v.line}  "${v.needle}"  (${v.from})`)
          .join("\n")}`,
      );
    }
    expect(failing.map((v) => `${v.file}:${v.line} ${v.needle}`)).toEqual([]);
  });

  test("PENDING is empty: a fact can be typed nowhere but src/facts.ts", () => {
    expect(PENDING).toEqual([]);
    expect(violations.filter((v) => isPending(v.file))).toEqual([]);
  });
});

// ============================================================================
// Cross-checks against the repo's own sources
// ============================================================================

describe("facts match the product's own sources", () => {
  test("version: ../src/main.zig, ../build.zig.zon, contracts.ts", () => {
    expect(repoFile("src/main.zig")).toContain("pub const version = build_options.version;");
    expect(repoFile("build.zig.zon")).toContain(`.version = "${FACTS.version}",`);
    expect(SITE_VERSION).toBe(FACTS.version);
    expect(contracts.SITE_VERSION).toBe(FACTS.version);
    expect(contracts.GITHUB_REPO_URL).toBe(FACTS.repo.url);
    expect(GITHUB_REPO_URL).toBe(`https://github.com/${FACTS.repo.slug}`);
  });

  test("zig: ../mise.toml and ../build.zig.zon", () => {
    expect(repoFile("mise.toml")).toMatch(new RegExp(`^zig = "${escapeRe(FACTS.zig)}"$`, "m"));
    expect(repoFile("build.zig.zon")).toContain(`.minimum_zig_version = "${FACTS.zig}",`);
    expect(repoFile("README.md")).toContain(`Requires Zig ${FACTS.zig}`);
  });

  test("license: ../LICENSE", () => {
    const license = repoFile("LICENSE");
    expect(license).toContain(`MIT + No Capture License (${FACTS.license})`);
    expect(license).toContain(`SPDX-License-Identifier: LicenseRef-${FACTS.license}`);
  });

  test("every live channel command is in ../README.md, except the short list the README does not carry", () => {
    const readme = repoFile("README.md");
    // `npx -y tiger-tla mcp` is not in the README (it names `ttla mcp`); shell/powershell on the site
    // use the short `https://tiger-tla.dev/install.{sh,ps1}` redirects while README keeps raw GitHub.
    const notInReadme: ReadonlySet<string> = new Set(["mcp", "shell", "powershell"]);
    for (const channel of fmt.liveChannels()) {
      for (const command of channel.commands) {
        // The README writes `a && b` chains as one command per line.
        const inReadme = command.split(" && ").every((part) => readme.includes(part));
        expect({ id: channel.id, command, inReadme }).toEqual({ id: channel.id, command, inReadme: !notInReadme.has(channel.id) });
      }
    }
    expect(readme).toContain(`curl -fsSL ${FACTS.installScripts.sh} | sh`);
    expect(readme).toContain(`irm ${FACTS.installScripts.ps1} | iex`);
    expect(readme).toContain(`- uses: ${FACTS.install.actionUses}`);
    // The old names are the channels' own commands.
    const install = FACTS.install;
    expect([install.unix, install.windows, install.npx, install.npmSdk, install.brew, install.nix, install.agentSkill, install.source]).toEqual(
      (["shell", "powershell", "npm", "js-sdk", "homebrew", "nix", "skill", "source"] as const).map((id) => fmt.channel(id).commands[0] ?? ""),
    );
    expect(FACTS.installScripts.sh).toBe(`https://raw.githubusercontent.com/${FACTS.repo.slug}/main/install.sh`);
    expect(FACTS.installScripts.ps1).toBe(`https://raw.githubusercontent.com/${FACTS.repo.slug}/main/install.ps1`);
    expect(install.unix).toBe("curl -fsSL https://tiger-tla.dev/install.sh | sh");
    expect(install.windows).toBe("irm https://tiger-tla.dev/install.ps1 | iex");
  });

  test("the Action snippet pins the same version as FACTS.version", () => {
    const snippet = fmt.actionSnippet();
    expect(FACTS.install.actionUses).toBe(`${FACTS.repo.slug}@v${FACTS.version}`);
    expect(FACTS.install.actionVersionInput).toBe(`v${FACTS.version}`);
    expect(snippet).toContain(`uses: ${FACTS.repo.slug}@v${FACTS.version}`);
    expect(snippet).toMatch(new RegExp(`^ {4}version: v${escapeRe(FACTS.version)}$`, "m"));
    const action = fmt.installers().find((installer) => installer.id === "action");
    expect(action?.command).toBe(snippet);
  });

  test("FACTS.channels: unique ids, something to show, sane links, a live tab for every system", () => {
    const ids = FACTS.channels.map((channel) => channel.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const channel of FACTS.channels) {
      const shows = channel.commands.length + (channel.snippet === undefined ? 0 : 1) + channel.links.length;
      expect({ id: channel.id, shows: shows > 0 }).toEqual({ id: channel.id, shows: true });
      for (const command of channel.commands) expect({ id: channel.id, oneLine: !command.includes("\n") }).toEqual({ id: channel.id, oneLine: true });
      for (const link of channel.links) expect({ id: channel.id, url: link.url, ok: /^(https:\/\/|\/[a-z])/.test(link.url) }).toEqual({ id: channel.id, url: link.url, ok: true });
      expect(channel.os.length).toBeGreaterThan(0);
    }
    const orders = fmt.installTabs().map((tab) => tab.tab.order);
    expect(new Set(orders).size).toBe(orders.length);
    for (const os of ["macos", "windows", "linux", "other"] as const) expect(fmt.installTabs().some((tab) => tab.id === fmt.defaultChannelFor(os))).toBe(true);
    // Pending ones never reach a rendering helper.
    for (const channel of FACTS.channels.filter((c) => c.status === "pending")) {
      expect(fmt.liveChannels().includes(channel)).toBe(false);
      expect(fmt.installers().some((installer) => installer.id === channel.id)).toBe(false);
    }
  });

  test("`npx ttla` appears nowhere under src/ (the npm package `ttla` is not ours: 404 on the registry)", () => {
    const wrong = new RegExp(`\\bnpx\\s+(-y\\s+)?${FACTS.binary}\\b`);
    const hits: string[] = [];
    for (const file of new Bun.Glob("src/**/*").scanSync({ cwd: SITE, dot: false })) {
      if (/\.(png|woff2|bin|wasm|ttf|ico|webp)$/.test(file)) continue;
      readFileSync(join(SITE, file), "utf8")
        .split("\n")
        .forEach((line, index) => {
          if (wrong.test(line)) hits.push(`${file}:${index + 1}`);
        });
    }
    expect(hits).toEqual([]);
  });

  test("Arena numbers that ../BENCHMARKS.md also carries match it", () => {
    // The runner, noise threshold, timeout and per-model counts are only on the
    // Arena site (URLs and the 2026-12-15 check date are in src/facts.ts).
    const bench = repoFile("BENCHMARKS.md");
    const arena = bench.slice(bench.indexOf("## Independent TLA⁺ Arena"), bench.indexOf("## Embedded"));
    expect(arena.length).toBeGreaterThan(200);
    expect(arena).toContain(`(run \`${FACTS.arena.runDate}\``);
    expect(arena).toContain(`\`v${FACTS.arena.measuredVersion}\` \`${FACTS.arena.measuredRevision}\``);
    expect(arena).toContain(`${FACTS.arena.sharedModels} shared models`);
    expect(arena).toContain(FACTS.arena.sourceRepoUrl);
    expect(arena).toContain(`\`${fmt.arenaAgreement()}\` agree`);
    for (const checker of FACTS.arena.checkers) {
      const row = arena
        .split("\n")
        .find((line) => line.startsWith("| ") && line.toLowerCase().includes(`\`${checker.name.toLowerCase()}\``));
      expect({ checker: checker.id, row: row !== undefined }).toEqual({ checker: checker.id, row: true });
      expect(row).toContain(`\`${fmt.seconds(checker.cpuSeconds)}\``);
      expect(row).toContain(`\`${fmt.megabytes(checker.medianPeakMemoryMb)}\``);
      expect(row).toContain(`${checker.solved} / ${FACTS.arena.examplesTotal}`);
    }
  });

  test("FuzzTLA, TraceSession and history numbers match ../BENCHMARKS.md", () => {
    const bench = repoFile("BENCHMARKS.md");
    expect(bench).toContain(`All ${FACTS.fuzztla.filed} filed findings`);
    expect(bench).toContain(`as of \`v${FACTS.fuzztla.closedAsOfVersion}\``);
    expect(bench).toContain(FACTS.fuzztla.harnessConfigUrl);
    const t = FACTS.traceSession;
    expect(bench).toContain(`**${t.wallMs} ms**`);
    expect(bench).toContain(`**${t.microsecondsPerPush} µs/push**`);
    expect(bench).toContain(`**${fmt.count(t.pushesPerSecond)} pushes/s**`);
    expect(bench).toContain(`\`${fmt.count(t.pushes)}\` online \`push()\` calls`);
    expect(bench).toContain(`\`${t.rssDeltaKiB} KiB\``);
    const c = FACTS.history.corpus105;
    for (const text of [fmt.count(c.modules), fmt.count(c.bothPass), fmt.count(c.bothCounterexample), `${c.ttlaWorkerMinutes} min`, `${fmt.count(c.tlcWorkerMinutes)} min`]) {
      expect(bench).toContain(text);
    }
    const h = FACTS.history.selfBenchRun17;
    expect(bench).toContain(`(\`${h.runId}\`, ${h.date})`);
    expect(bench).toContain(`**\`tiger-tla ${h.versionLabel}\`** | **${h.suite2Seconds} s** | **${h.geomeanVsTlc}×** | **${h.suite2RamMb} MB** | **${h.quickSuiteMs} ms** *(${h.quickSuiteRamMb} MB)*`);
    expect(bench).toContain(`${fmt.count(h.quickSuiteTlcMs)} ms *(${h.quickSuiteTlcRamGb} GB)*`);
  });

  test("MCP tool count and names: ../src/mcp.zig tools_list_json", () => {
    const mcp = repoFile("src/mcp.zig");
    const start = mcp.indexOf("const tools_list_json =");
    expect(start).toBeGreaterThan(0);
    const block = mcp.slice(start, mcp.indexOf(";", start));
    const names = [...block.matchAll(/\\"name\\":\\"([a-z_]+)\\"/g)].map((match) => match[1]);
    expect(names.length).toBe(FACTS.mcp.tools);
    expect(names).toEqual([...FACTS.mcp.toolNames]);
  });

  test("debugger address and LSP version: ../src/main.zig, ../src/dap.zig, ../src/lsp.zig", () => {
    expect(repoFile("src/main.zig")).toContain(`ttla debug [--stdio | --port ${FACTS.debugger.port}]`);
    const dap = repoFile("src/dap.zig");
    expect(dap).toContain(`\`${FACTS.debugger.host}:<opts.port>\` (default ${FACTS.debugger.port})`);
    expect(dap).toContain(`parseIp4("${FACTS.debugger.host}"`);
    expect(repoFile("src/lsp.zig")).toContain(`LSP ${FACTS.lspVersion}`);
  });

  test("playground WebAssembly exports and imports: public/tiger-tla.wasm (run `bun run build` first)", async () => {
    const path = join(SITE, "public", "tiger-tla.wasm");
    const file = Bun.file(path);
    if (!(await file.exists())) throw new Error(`${path} is missing: run \`bun run build\` before \`bun test\``);
    const module = new WebAssembly.Module(await file.arrayBuffer());
    const exports = WebAssembly.Module.exports(module);
    expect(exports.length).toBe(FACTS.wasm.playgroundExports);
    expect(exports.map((e) => e.name)).toContain("__stack_pointer");
    expect(WebAssembly.Module.imports(module).length).toBe(FACTS.wasm.imports);
  });

  test("liveness product cap: ../src/liveness.zig", () => {
    expect(FACTS.limits.livenessProductNodes).toBe(2 ** 31);
    expect(repoFile("src/liveness.zig")).toContain("const product_max: u64 = 1 << 31;");
  });

  test("derived values are computed, not typed", () => {
    const ttla = FACTS.arena.checkers.find((c) => c.id === "ttla");
    const tlc = FACTS.arena.checkers.find((c) => c.id === "tlc");
    if (ttla === undefined || tlc === undefined) throw new Error("Arena rows for ttla and TLC are required");
    expect(fmt.arenaTimesLessCpuThanTlc()).toBe(`${Math.floor(tlc.cpuSeconds / ttla.cpuSeconds)}×`);
    // ttla has the lowest total CPU of the timed checkers (the only ordering claim the site makes).
    expect(Math.min(...FACTS.arena.checkers.map((c) => c.cpuSeconds))).toBe(ttla.cpuSeconds);
    expect(FACTS.arena.checkers.length).toBe(6);
    expect(FACTS.fuzztla.closed).toBe(FACTS.fuzztla.filed);
    expect(FACTS.fuzztla.earlyFixes + FACTS.fuzztla.lateFixes).toBe(FACTS.fuzztla.closed);
    expect(FACTS.arena.measuredVersion).not.toBe(FACTS.version);
    // The long date round-trips to the ISO run date.
    const parsed = new Date(`${fmt.arenaDate()} UTC`);
    expect(parsed.toISOString().slice(0, 10)).toBe(FACTS.arena.runDate);
    // design/COPY.md "Home": the description is the headline plus the lead; the meta description opens with headline and subhead.
    expect(CLAIMS.description).toBe(`${CLAIMS.headline} ${CLAIMS.lead}`);
    expect(CLAIMS.metaDescription.startsWith(`${CLAIMS.headline} ${CLAIMS.subhead} `)).toBe(true);
    expect(CLAIMS.metaDescription.length).toBeLessThanOrEqual(160);
    // "Fastest" is the headline, in the project's own voice; a rank never is.
    expect(JSON.stringify({ FACTS, CLAIMS })).not.toMatch(/#1\b|\brank(ed|s)?\b|leaderboard|telemetry|outbound/i);
  });
});

// ============================================================================
// Served outputs
// ============================================================================

const ORIGIN = "https://tiger-tla.test";

/** A one-example catalog in the shape of the synced `/presets.js` (the facts under test are not the examples). */
const PRESET_CATALOG = parsePresetCatalog(
  'export const PRESET_GROUPS = [\n  {"id": "g", "label": "Group G"}\n];\nexport const PRESETS = [\n  {"id": "p", "group": "g", "name": "Preset P", "note": "what p shows", "tla": "---- MODULE P ----\\n====", "cfg": "INIT Init"}\n];\n',
);

const edgeFor = (path: string): EdgeContext => {
  const env = {
    ASSETS: { fetch: async () => new Response("not used", { status: 500 }) },
    SHARES_KV: { get: async () => null },
  } as unknown as WorkerEnv;
  const url = new URL(`${ORIGIN}${path}`);
  return { request: new Request(url), url, env, ctx: {} as EdgeContext["ctx"], origin: ORIGIN };
};

/** The Worker's own markers around a bare document; index.html's static head is checked by the source walk. */
const SHELL = `<!doctype html><html><head>${SHELL_MARKERS.HEAD_START}<title>x</title>${SHELL_MARKERS.HEAD_END}</head><body><div id="root">${SHELL_MARKERS.ROOT_FALLBACK}</div></body></html>`;

/**
 * Claims forbidden in anything a crawler or an agent reads (DESIGN.md §6 v3). "Fastest" is allowed: it is the headline, in the
 * project's own voice. A rank, or anything about telemetry or networking, is not.
 */
const FORBIDDEN_CLAIMS: ReadonlyArray<RegExp> = [
  /#1\b/,
  /\branked\b/i,
  /\bleaderboard\b/i,
  /zero network/i,
  /\bnm -u\b/,
  /\botool\b/,
  /telemetry/i,
  /outbound connection/i,
  /\bphones?[- ]home\b/i,
  /static binary/i,
  /native JIT/i,
];

/**
 * Arena numerals that must never appear in a summary (home HTML, /index.md,
 * /llms.txt, /skill.md, OG cards, meta descriptions): every checker's CPU
 * total in both forms, the run date in both forms, the measured version, the
 * shared model count, the memory figures, the solved counts, the derived
 * ratio, the conformance counts and the per-push timing. The benchmarks
 * article carries them all.
 */
const ARENA_NUMERALS: ReadonlyArray<Needle> = (() => {
  const a = FACTS.arena;
  const texts = new Set<string>([
    a.runDate,
    fmt.arenaDate(),
    a.measuredVersion,
    `${a.sharedModels} shared`,
    fmt.arenaTimesLessCpuThanTlc(),
    fmt.count(a.conformance.modules),
    fmt.count(a.conformance.agreed),
    `${a.conformance.agreePercent}%`,
    String(FACTS.traceSession.microsecondsPerPush),
    fmt.count(FACTS.traceSession.pushesPerSecond),
    String(FACTS.traceSession.pushesPerSecond),
  ]);
  for (const checker of a.checkers) {
    texts.add(String(checker.cpuSeconds));
    texts.add(checker.cpuSeconds.toLocaleString("en-US", { maximumFractionDigits: 6 }));
    texts.add(fmt.megabytes(checker.medianPeakMemoryMb));
    texts.add(fmt.arenaSolved(checker.id));
    texts.add(`${checker.solved} of ${a.examplesTotal}`);
  }
  return [...texts].map((text) => needle(text, "FACTS.arena"));
})();

const arenaNumeralsIn = (text: string): ReadonlyArray<string> =>
  ARENA_NUMERALS.filter((n) => n.pattern.test(text)).map((n) => n.text);

const staleNeedles = NEEDLES.filter((n) => n.from === "STALE");

/**
 * STALE text found in a served document. History numbers are allowed only in
 * a section whose heading states their provenance ("Self-run …" or the old
 * campaign's version), which only the benchmarks article has.
 */
const staleIn = (text: string): ReadonlyArray<string> => {
  const found: string[] = [];
  const provenance = (heading: string): boolean =>
    /self-run/i.test(heading) || heading.includes(`v${FACTS.history.corpus105.version}`);
  let h2 = "";
  let h3 = "";
  let inFence = false;
  for (const line of text.split("\n")) {
    if (/^(```|~~~)/.test(line)) inFence = !inFence;
    if (!inFence) {
      const heading = /^(#{1,6}) (.*)$/.exec(line);
      if (heading !== null) {
        const level = heading[1]?.length ?? 0;
        if (level <= 2) {
          h2 = heading[2] ?? "";
          h3 = "";
        } else h3 = heading[2] ?? "";
      }
    }
    for (const n of staleNeedles) {
      if (!n.pattern.test(line)) continue;
      if (HISTORY_STALE.has(n.text) && (provenance(h2) || provenance(h3))) continue;
      found.push(`${n.text} :: ${line.slice(0, 160)}`);
    }
  }
  return found;
};

const forbiddenIn = (text: string): ReadonlyArray<string> =>
  FORBIDDEN_CLAIMS.flatMap((re) => {
    const match = re.exec(text);
    return match === null ? [] : [`${re} :: ${text.slice(Math.max(0, match.index - 60), match.index + 60)}`];
  });

describe("served outputs carry the current facts and nothing stale", () => {
  const served = async (): Promise<ReadonlyArray<readonly [string, string]>> => {
    const meta = await resolveRouteMeta(edgeFor("/"), { _tag: "Home" });
    const homeHtml = injectEdgeMeta(SHELL, meta, ORIGIN);
    const indexMd = await (await handleMarkdownRoute(edgeFor("/index.md"), { _tag: "Home" })).text();
    const downloadsMeta = await resolveRouteMeta(edgeFor("/downloads"), { _tag: "Downloads" });
    const downloadsMd = await (await handleMarkdownRoute(edgeFor("/downloads.md"), { _tag: "Downloads" })).text();
    return [
      ["/ (Worker HTML)", homeHtml],
      ["/index.md", indexMd],
      ["/llms.txt", buildLlmsTxt(ORIGIN)],
      ["/llms-full.txt", buildLlmsFullTxt(ORIGIN, PRESET_CATALOG)],
      ["/skill.md", SKILL_MD],
      ["/downloads (Worker HTML)", injectEdgeMeta(SHELL, downloadsMeta, ORIGIN)],
      ["/downloads.md", downloadsMd],
    ];
  };

  /** The summaries: they carry the headline and a link to the receipts, never the receipts themselves. */
  const summaries = async (): Promise<ReadonlyArray<readonly [string, string]>> =>
    (await served()).filter(([name]) => name !== "/llms-full.txt" && !name.startsWith("/downloads"));

  test("each names the current version", async () => {
    for (const [name, text] of await served()) {
      expect({ name, version: text.includes(FACTS.version) }).toEqual({ name, version: true });
    }
  });

  /**
   * What a reader of a served HTML page sees: the home page is its own tree now, whose drawings are
   * SVG coordinates (not claims) and whose bar table carries each checker's CPU time as visually
   * hidden text (design/COPY.md "The benchmark": no numeral drawn). Both are dropped before the check.
   */
  const readerVisible = (name: string, text: string): string =>
    name.endsWith("(Worker HTML)") ? text.replace(/<svg\b[\s\S]*?<\/svg>/g, "").replace(/<span class="sr-only">[^<]*<\/span>/g, "") : text;

  test("summaries state the headline and link to the benchmarks, with no Arena numeral and nothing about networking", async () => {
    for (const [name, raw] of await summaries()) {
      const text = readerVisible(name, raw);
      expect({ name, headline: text.includes(CLAIMS.headline) }).toEqual({ name, headline: true });
      expect({ name, benchmarksLink: text.includes("/docs/explanation/benchmarks") }).toEqual({ name, benchmarksLink: true });
      expect({ name, numerals: arenaNumeralsIn(text) }).toEqual({ name, numerals: [] });
      expect({ name, forbidden: forbiddenIn(text) }).toEqual({ name, forbidden: [] });
    }
  });

  test("the benchmarks article carries every receipt: date, measured version, each CPU total, conformance counts", () => {
    const doc = DOCS_CATALOG.find((entry) => entry.path === "/docs/explanation/benchmarks");
    if (doc === undefined) throw new Error("the benchmarks article is missing from DOCS_CATALOG");
    const text = `${doc.directAnswer}\n${doc.markdown}`;
    expect(doc.directAnswer.startsWith(CLAIMS.fastestBasis)).toBe(true);
    expect(text).toContain(fmt.arenaDate());
    expect(text).toContain(`ttla ${FACTS.arena.measuredVersion}`);
    expect(text).toContain(FACTS.arena.measuredRevision);
    for (const checker of FACTS.arena.checkers) expect({ checker: checker.id, cpu: text.includes(fmt.seconds(checker.cpuSeconds)) }).toEqual({ checker: checker.id, cpu: true });
    const c = FACTS.arena.conformance;
    expect(text).toContain(`${fmt.count(c.agreed)} of ${fmt.count(c.modules)}`);
    expect(text).toContain(`crashed on ${c.crashes}`);
    expect(text).toContain(`${c.unresolvedDisputes} disagreements are unresolved`);
    expect(text).toContain(CLAIMS.arenaOrdering);
    expect(text).toContain(CLAIMS.arenaConditions);
  });

  test("the limits article exists, with no Arena numeral", () => {
    const doc = DOCS_CATALOG.find((entry) => entry.path === "/docs/explanation/limits");
    if (doc === undefined) throw new Error("the limits article is missing from DOCS_CATALOG");
    expect(arenaNumeralsIn(`${doc.directAnswer}\n${doc.markdown}`)).toEqual([]);
    expect(forbiddenIn(doc.markdown)).toEqual([]);
  });

  test("no page output contains a pending channel's command, snippet or link", async () => {
    const pending = FACTS.channels.filter((channel) => channel.status === "pending");
    expect(pending.length).toBeGreaterThan(0);
    // The App's renders of the two pages that show channels, besides what the Worker serves.
    const { NO_SHARES_OR_PRESETS, renderAppHtml } = await import("../src/server/render.ts");
    const outputs: ReadonlyArray<readonly [string, string]> = [
      ...(await served()),
      ["/downloads (the App's server render)", await renderAppHtml("/downloads", NO_SHARES_OR_PRESETS)],
      ["/ (the App's server render)", await renderAppHtml("/", NO_SHARES_OR_PRESETS)],
    ];
    for (const channel of pending) {
      const needles = [...channel.commands, ...channel.links.map((link) => link.url), ...(channel.snippet === undefined ? [] : [channel.snippet.code])];
      for (const [name, text] of outputs) {
        const found = needles.filter((needle) => text.includes(needle));
        expect({ channel: channel.id, name, found }).toEqual({ channel: channel.id, name, found: [] });
      }
    }
  });

  test("none contains a STALE needle or a forbidden claim", async () => {
    for (const [name, text] of await served()) {
      expect({ name, stale: staleIn(text) }).toEqual({ name, stale: [] });
      expect({ name, forbidden: forbiddenIn(text) }).toEqual({ name, forbidden: [] });
    }
  });

  test("Accept: text/markdown on / serves the same Markdown as /index.md", async () => {
    const viaMirror = await (await handleMarkdownRoute(edgeFor("/index.md"), { _tag: "Home" })).text();
    const viaAccept = await (await handleMarkdownRoute(edgeFor("/"), { _tag: "Home" })).text();
    expect(viaAccept).toBe(viaMirror);
    expect(staleIn(viaAccept)).toEqual([]);
  });

  test("every docs Markdown mirror is free of STALE needles outside a provenance section", async () => {
    for (const doc of DOCS_CATALOG) {
      const route = { _tag: "DocsArticle", quadrant: doc.quadrant, slug: doc.slug } as const;
      const text = await (await handleMarkdownRoute(edgeFor(`${doc.path}.md`), route)).text();
      expect({ path: doc.path, stale: staleIn(text), forbidden: forbiddenIn(text) }).toEqual({ path: doc.path, stale: [], forbidden: [] });
    }
  });

  test("OG card text has no STALE needle, forbidden claim or Arena numeral", async () => {
    // og.ts statically imports the workerd build, which cannot initialise under bun.
    mock.module("@cf-wasm/og/workerd", () => ({ ImageResponse: { async: async () => new Response(null) } }));
    const { pageCardFor } = await import("../src/server/og.ts");
    const slugs = [
      "home",
      "learn",
      "docs",
      "playground",
      "downloads",
      ...LEARN_CHAPTER_SLUGS.map((slug) => `learn-${slug}`),
      ...DOCS_CATALOG.map((doc) => `docs-${doc.quadrant}-${doc.slug}`),
    ];
    for (const slug of slugs) {
      const page = pageCardFor(slug);
      expect({ slug, found: page !== null }).toEqual({ slug, found: true });
      const text = `${page?.card.title ?? ""}\n${page?.card.subtitle ?? ""}`;
      expect({ slug, stale: staleIn(text), forbidden: forbiddenIn(text), numerals: arenaNumeralsIn(text) }).toEqual({
        slug,
        stale: [],
        forbidden: [],
        numerals: [],
      });
    }
    // The home card carries the headline (design/COPY.md "House rules").
    expect(pageCardFor("home")?.card.title).toBe(CLAIMS.headline);
  });
});
