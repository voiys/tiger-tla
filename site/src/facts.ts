/**
 * The ONE place a product fact may be typed (DESIGN.md §6). Every page, docs
 * article, the Worker's HTML, `/index.md`, `/llms*.txt`, `/skill.md` and the OG
 * cards import from here; `test/facts.test.ts` fails on a fact literal anywhere
 * else and cross-checks these values against the repo (`../src/main.zig`,
 * `../build.zig.zon`, `../mise.toml`, `../README.md`, `../BENCHMARKS.md`,
 * `../src/mcp.zig`).
 *
 * Rules: DOM-free, no imports from the rest of the site. Numbers are numbers;
 * formatting lives in `fmt`. Each value names its source and the date it was
 * checked (all checked 2026-12-15).
 * When the TLA+ Arena reruns, edit `FACTS.arena` once and every output follows.
 */

// The site's identity (version, license, the repository and the two outside pages every footer links)
// lives in src/facts/identity.ts, so the shell carries it without the rest of this module.
import { ARENA_ROOT, ARENA_URL, FUZZTLA_FINDINGS_URL, FUZZTLA_REPO, LICENSE, RELEASES_URL, REPO_SLUG, REPO_URL, VERSION } from "./facts/identity.ts";

export { ARENA_URL, FUZZTLA_FINDINGS_URL, LICENSE, RELEASES_URL, REPO_URL, VERSION };
const RAW_MAIN = `https://raw.githubusercontent.com/${REPO_SLUG}/main`;
/** ../mise.toml `zig = "0.17.1"`; ../build.zig.zon `.minimum_zig_version`; README "Build from source" (checked 2026-12-15). */
const ZIG = "0.17.1";
/** npm `tiger-tla` (the CLI launcher) and `@tiger-tla/core` (the WebAssembly SDK), both 0.12.1 on the registry (checked 2026-12-15). */
const CLI_NPM = "tiger-tla";
const SDK_NPM = "@tiger-tla/core";
/** The installer scripts on main: both answer 200 (checked 2026-12-15). The Worker redirects /install.sh and /install.ps1 here. */
const INSTALL_SH = `${RAW_MAIN}/install.sh`;
const INSTALL_PS1 = `${RAW_MAIN}/install.ps1`;
/** Short installer URLs served by this site's Worker (302 to INSTALL_SH / INSTALL_PS1). */
const SITE_INSTALL_SH = "https://tiger-tla.dev/install.sh";
const SITE_INSTALL_PS1 = "https://tiger-tla.dev/install.ps1";
const LATEST_RELEASE_URL = `${REPO_URL}/releases/latest`;
/** The Action at the release tag (`action.yml` auto-resolves from `github.action_ref`; snippets also pin `with: version:` explicitly). */
const ACTION_USES = `${REPO_SLUG}@v${VERSION}`;
const ACTION_VERSION_INPUT = `v${VERSION}`;

/** GitHub Actions step with `with: version:` pinned explicitly to the release tag. */
const actionSnippet = (spec = "specs/MyProtocol.tla", args = "-workers auto --diff-trace"): string =>
  [`- uses: ${ACTION_USES}`, `  with:`, `    version: ${ACTION_VERSION_INPUT}`, `    spec: ${spec}`, `    args: ${args}`].join("\n");

// ============================================================================
// Distribution channels: every way to get the product, one ordered list
// ============================================================================

export type ChannelId =
  | "homebrew"
  | "shell"
  | "powershell"
  | "npm"
  | "nix"
  | "pypi"
  | "release"
  | "source"
  | "js-sdk"
  | "native-sdk"
  | "action"
  | "mcp"
  | "skill"
  | "editor";
/** The three ruled groups of /downloads (design/COPY.md "Downloads"). */
export type ChannelGroup = "install" | "code" | "tools";
/** `live`: shown everywhere. `pending`: never rendered anywhere; flip it to "live" once `bun scripts/check-channels.ts` says so. */
type ChannelStatus = "live" | "pending";
type ChannelOs = "macos" | "windows" | "linux";
/** What the visitor's browser reports, reduced (src/ui/platform.ts); "other" covers phones, ChromeOS and unknowns. */
export type VisitorOs = ChannelOs | "other";

interface ChannelLink {
  readonly label: string;
  /** Absolute for external pages, root-relative for this site's own. */
  readonly url: string;
}

interface ChannelSnippet {
  /** Shown in the code block's title bar; the copy button says "Copy {title}". */
  readonly title: string;
  readonly lang: "yaml" | "json";
  readonly code: string;
}

interface ChannelTab {
  /** The tab's label in the install tabs (home and /downloads). */
  readonly label: string;
  /** The small line under the command in the tab. The tab shows the channel's first command only. */
  readonly note?: string;
  /** Position in the tab row (design/COPY.md "Install": Homebrew, Shell, PowerShell, npm, Nix, MCP, WASM SDK, PyPI). */
  readonly order: number;
}

export interface Channel {
  readonly id: ChannelId;
  /** The row's name on /downloads. */
  readonly label: string;
  readonly group: ChannelGroup;
  readonly status: ChannelStatus;
  /** One copyable line each; empty for a channel that is only a download. */
  readonly commands: ReadonlyArray<string>;
  /** A multi-line block (the Action step, the MCP config). */
  readonly snippet?: ChannelSnippet;
  /** The plain line (design/COPY.md "Downloads"). `code` in backticks, `[label](/path)` for a link. */
  readonly note?: string;
  readonly links: ReadonlyArray<ChannelLink>;
  /** The operating systems it serves. */
  readonly os: ReadonlyArray<ChannelOs>;
  /** Set when the channel is one of the install tabs. */
  readonly tab?: ChannelTab;
}

const EVERY_OS: ReadonlyArray<ChannelOs> = ["macos", "linux", "windows"];

/** The MCP server entry for an agent's config file: the same launcher as the command (arrays of words kept on one line). */
const MCP_CONFIG = JSON.stringify({ mcpServers: { [CLI_NPM]: { command: "npx", args: ["-y", CLI_NPM, "mcp"] } } }, null, 2).replace(
  /\[\s+((?:"[^"]*",?\s*)+)\]/g,
  (_match, items: string) => `[${items.trim().split(/,\s*/).join(", ")}]`,
);

/**
 * Every way to get ttla, in display order (design/COPY.md "Downloads" and home cell 9 "Install").
 * Each entry says where it was checked and when. `bun scripts/check-channels.ts` re-checks all
 * of them against the registries, GitHub and the running launcher before a deploy.
 */
const CHANNELS: ReadonlyArray<Channel> = [
  /** github.com/voiys/homebrew-tap Formula/tiger-tla.rb `version "0.12.1"`, macOS and Linux archives of v0.12.1 (raw file, checked 2026-12-15); README "Install". */
  {
    id: "homebrew",
    label: "Homebrew",
    group: "install",
    status: "live",
    commands: ["brew install voiys/tap/tiger-tla"],
    note: "macOS and Linux.",
    links: [{ label: "voiys/homebrew-tap", url: "https://github.com/voiys/homebrew-tap" }],
    os: ["macos", "linux"],
    tab: { label: "Homebrew", note: "macOS and Linux.", order: 1 },
  },
  /** install.sh on main answers 200 (checked 2026-12-15): latest release, SHA-256 checked, ~/.local/bin, macOS and Linux; README "Install". */
  {
    id: "shell",
    label: "Shell installer",
    group: "install",
    status: "live",
    commands: [`curl -fsSL ${SITE_INSTALL_SH} | sh`],
    note: "macOS and Linux. Checks the download and puts `ttla` in `~/.local/bin`.",
    links: [{ label: "install.sh", url: `${REPO_URL}/blob/main/install.sh` }],
    os: ["macos", "linux"],
    tab: { label: "Shell", note: "macOS and Linux. Puts `ttla` in `~/.local/bin`.", order: 2 },
  },
  /** install.ps1 on main answers 200 (checked 2026-12-15): x86_64 Windows; README "Install". */
  {
    id: "powershell",
    label: "PowerShell installer",
    group: "install",
    status: "live",
    commands: [`irm ${SITE_INSTALL_PS1} | iex`],
    note: "Windows.",
    links: [{ label: "install.ps1", url: `${REPO_URL}/blob/main/install.ps1` }],
    os: ["windows"],
    tab: { label: "PowerShell", note: "Windows.", order: 3 },
  },
  /** npm `tiger-tla` 0.12.1, bins `ttla` and `tiger-tla`, engines node >=20 (registry, checked 2026-12-15): fetches the release archive on first run and checks its pinned SHA-256; README "Install". */
  {
    id: "npm",
    label: "npm",
    group: "install",
    status: "live",
    commands: [`npx ${CLI_NPM} -workers auto Spec.tla`],
    note: "No install. Fetches the release for your system the first time.",
    links: [{ label: "tiger-tla on npm", url: `https://www.npmjs.com/package/${CLI_NPM}` }],
    os: EVERY_OS,
    tab: { label: "npm", note: "No install. Needs Node.js.", order: 4 },
  },
  /** flake.nix on main answers 200 (aarch64/x86_64 darwin and linux), checked 2026-12-15; README "Install". */
  {
    id: "nix",
    label: "Nix",
    group: "install",
    status: "live",
    commands: [`nix run github:${REPO_SLUG} -- -workers auto Spec.tla`],
    links: [{ label: "flake.nix", url: `${REPO_URL}/blob/main/flake.nix` }],
    os: ["macos", "linux"],
    tab: { label: "Nix", order: 5 },
  },
  /** PyPI `tiger-tla`: https://pypi.org/pypi/tiger-tla/json and /simple/tiger-tla/ answer 404 (checked 2026-12-15). Not published, so never rendered. */
  {
    id: "pypi",
    label: "PyPI",
    group: "install",
    status: "pending",
    commands: [`uvx ${CLI_NPM} -workers auto Spec.tla`],
    links: [{ label: "tiger-tla on PyPI", url: `https://pypi.org/project/${CLI_NPM}/` }],
    os: EVERY_OS,
    tab: { label: "PyPI", order: 8 },
  },
  /** GitHub release v0.12.1 (published 2026-12-14) with the archives in FACTS.platforms and SHA256SUMS.txt (`gh api …/releases/latest`, checked 2026-12-15). */
  {
    id: "release",
    label: "Release archives",
    group: "install",
    status: "live",
    commands: [],
    note: "macOS, Linux and Windows builds with checksums.",
    links: [{ label: "Latest release", url: LATEST_RELEASE_URL }],
    os: EVERY_OS,
  },
  /** README "Build from source": "Requires Zig 0.17.1" and the three commands (checked 2026-12-15). */
  {
    id: "source",
    label: "From source",
    group: "install",
    status: "live",
    commands: [`git clone ${REPO_URL}.git && cd tiger-tla && zig build -Doptimize=safe`],
    note: `Needs Zig ${ZIG}.`,
    links: [],
    os: EVERY_OS,
  },
  /** npm `@tiger-tla/core` 0.12.1 (registry, checked 2026-12-15): the zero-import WebAssembly SDK; README "Install". */
  {
    id: "js-sdk",
    label: "JavaScript and TypeScript",
    group: "code",
    status: "live",
    commands: [`npm i ${SDK_NPM}`],
    note: "The checker as a WebAssembly library.",
    links: [{ label: "@tiger-tla/core on npm", url: `https://www.npmjs.com/package/${SDK_NPM}` }],
    os: EVERY_OS,
    tab: { label: "WASM SDK", note: "The checker as a library for JavaScript and TypeScript.", order: 7 },
  },
  /**
   * Every macOS, Linux and Windows archive of v0.12.1 holds lib/libtiger_tla.* (tiger_tla.lib on
   * Windows) and include/tiger_tla.{h,hpp}; the wasm32 archive does not (tar and zip listings, checked
   * 2026-12-15). Shared Linux builds are in the two `-sdk-…-linux-gnu` archives.
   */
  {
    id: "native-sdk",
    label: "C, C++ and Zig",
    group: "code",
    status: "live",
    commands: [],
    note: "`libtiger_tla` and its headers are in the macOS, Linux and Windows release archives.",
    links: [
      { label: "Embedding guide", url: "/docs/guides/embed-sdk" },
      { label: "Latest release", url: LATEST_RELEASE_URL },
    ],
    os: EVERY_OS,
  },
  /** action.yml auto-resolves `version` from `github.action_ref` (or `latest`); the snippet pins `version:` explicitly. */
  {
    id: "action",
    label: "GitHub Actions",
    group: "tools",
    status: "live",
    commands: [],
    snippet: { title: "GitHub Actions", lang: "yaml", code: actionSnippet() },
    links: [{ label: "action.yml", url: `${REPO_URL}/blob/v${VERSION}/action.yml` }],
    os: EVERY_OS,
  },
  /**
   * `npx -y tiger-tla mcp` answers `initialize` and `tools/list` (run 2026-12-15); `ttla mcp` is
   * ../src/mcp.zig. No listing in the official MCP registry (0 results for tiger-tla, checked 2026-12-15).
   */
  {
    id: "mcp",
    label: "MCP server",
    group: "tools",
    status: "live",
    // The two `mcp add` lines follow each CLI's own `--help` usage, read from the installed binaries on
    // 2026-12-15: `claude mcp add [options] <name> <commandOrUrl> [args...]` (its stdio example puts the
    // server command after `--`) and `codex mcp add [OPTIONS] <NAME> (--url <URL> | -- <COMMAND>...)`
    // (also `override_usage` in openai/codex codex-rs/cli/src/mcp_cmd.rs). Codex stores servers as TOML,
    // so the JSON entry is not for it.
    commands: [`npx -y ${CLI_NPM} mcp`, `claude mcp add ${CLI_NPM} -- npx -y ${CLI_NPM} mcp`, `codex mcp add ${CLI_NPM} -- npx -y ${CLI_NPM} mcp`],
    snippet: { title: "MCP config", lang: "json", code: MCP_CONFIG },
    note: "The first line starts the server. The next two add it to Claude Code and to Codex. Any other agent that speaks MCP takes the JSON entry below. With ttla installed, `ttla mcp` does the same.",
    links: [],
    os: EVERY_OS,
    tab: { label: "MCP", note: "For coding agents. [Setup for Claude Code, Codex and others](/downloads#channel-mcp).", order: 6 },
  },
  /** skills/tiger-tla/SKILL.md on main answers 200 (checked 2026-12-15); README "Coding agent skill … via skills.sh". The `skills add` run itself was not tried. */
  {
    id: "skill",
    label: "Agent skill",
    group: "tools",
    status: "live",
    commands: [`npx skills add ${REPO_SLUG}`],
    note: "A short instruction file that teaches a coding agent to use ttla.",
    links: [],
    os: EVERY_OS,
  },
  /** `ttla lsp`: LSP 3.17 on stdio (../src/lsp.zig; live `initialize`, checked 2026-12-15). */
  {
    id: "editor",
    label: "Editor",
    group: "tools",
    status: "live",
    commands: ["ttla lsp"],
    note: "Completions, errors and go-to-definition.",
    links: [{ label: "Editor guide", url: "/docs/guides/editor-lsp" }],
    os: EVERY_OS,
  },
];

const channelById = (id: ChannelId): Channel => {
  const found = CHANNELS.find((channel) => channel.id === id);
  if (found === undefined) throw new Error(`facts: no channel ${id}`);
  return found;
};

/** The first command of a channel (FACTS.install reads these, so the old names keep working). */
const commandOf = (id: ChannelId): string => {
  const command = channelById(id).commands[0];
  if (command === undefined) throw new Error(`facts: channel ${id} has no command`);
  return command;
};

/** The install tab picked for each operating system (design/COPY.md "Install": macOS Homebrew, Windows PowerShell, Linux Shell, else npm). */
const DEFAULT_CHANNEL: Readonly<Record<VisitorOs, ChannelId>> = { macos: "homebrew", windows: "powershell", linux: "shell", other: "npm" };

export const FACTS = {
  /** ../src/main.zig:15 `pub const version = "0.12.1";`; ../build.zig.zon:3; GitHub release v0.12.1 published 2026-12-14; npm `latest` (checked 2026-12-15). */
  version: VERSION,
  /** ../mise.toml `zig = "0.17.1"`; ../build.zig.zon `.minimum_zig_version`; README "Build from source" (checked 2026-12-15). */
  zig: ZIG,
  license: LICENSE,
  /** First GitHub release v0.1.0 (`gh api …/releases`, checked 2026-12-15). */
  firstReleaseDate: "2026-12-03",
  /** README "The command is `ttla`"; install.sh:78-79 also links `tiger-tla` (checked 2026-12-15). */
  binary: "ttla",
  /** LSP 3.17 server on stdio (`src/lsp.zig:1`; live `initialize` response, checked 2026-12-15). */
  lspVersion: "3.17",
  repo: {
    /** `gh api repos/voiys/tiger-tla/contributors`: one human contributor plus a bot (checked 2026-12-15). */
    maintainers: 1,
    slug: REPO_SLUG,
    url: REPO_URL,
    releasesUrl: RELEASES_URL,
    latestReleaseUrl: LATEST_RELEASE_URL,
    tagUrl: `${REPO_URL}/releases/tag/v${VERSION}`,
    benchmarksUrl: `${REPO_URL}/blob/main/BENCHMARKS.md`,
    issuesUrl: `${REPO_URL}/issues`,
    embeddingDocUrl: `${REPO_URL}/blob/main/docs/EMBEDDING.md`,
    licenseUrl: `${REPO_URL}/blob/main/LICENSE`,
  },
  /**
   * Every way to get ttla (see CHANNELS above): the downloads page, the install tabs, the Markdown
   * mirror and the agent files all render from this list. Only `live` entries are ever shown.
   */
  channels: CHANNELS,
  /** The installer scripts' raw URLs on main; the Worker answers /install.sh and /install.ps1 with a 302 to these. */
  installScripts: { sh: INSTALL_SH, ps1: INSTALL_PS1 },
  /**
   * The old names for the install commands, derived from FACTS.channels (one source). Kept for the
   * pages, docs and agent files that already read them; test/facts.test.ts checks them against ../README.md.
   */
  install: {
    unix: commandOf("shell"),
    windows: commandOf("powershell"),
    npx: commandOf("npm"),
    npmSdk: commandOf("js-sdk"),
    brew: commandOf("homebrew"),
    nix: commandOf("nix"),
    agentSkill: commandOf("skill"),
    source: commandOf("source"),
    /** GitHub Action at the release tag. */
    actionUses: ACTION_USES,
    /** action.yml auto-resolves `version` from `github.action_ref`; snippets also pin `with: version:` explicitly. */
    actionVersionInput: ACTION_VERSION_INPUT,
  },
  /**
   * Independent TLA+ Arena run of 2026-12-14. Pages
   * fetched 2026-12-15: overview, /checkers/ttla/, /performance/, /methodology/,
   * plus raw results/examples/*.json from soasme/tlaplus-arena@gh-pages.
   * ../BENCHMARKS.md:103-115 repeats the CPU, memory and results columns.
   */
  arena: {
    url: ARENA_URL,
    overviewUrl: `${ARENA_ROOT}/`,
    performanceUrl: `${ARENA_ROOT}/performance/`,
    methodologyUrl: `${ARENA_ROOT}/methodology/`,
    conformanceUrl: `${ARENA_ROOT}/conformance/`,
    sourceRepoUrl: "https://github.com/soasme/tlaplus-arena",
    /** Footer "Built on 2026-12-14"; raw JSON `'date': '2026-12-14'`. */
    runDate: "2026-12-14",
    /** Revision 26669a81f0df: build.zig.zon says 0.11.0, two commits before the v0.11.0 tag. NOT the current version. */
    measuredVersion: "0.11.0",
    measuredRevision: "26669a8",
    /** "CPU seconds for the 154 models every timed checker solves" (/performance/). */
    sharedModels: 154,
    /** tlaplus/Examples models in the run ("158 of 158"). */
    examplesTotal: 158,
    /** /performance/: "a GitHub-hosted runner (Linux x86_64, 4 CPUs), with one worker". */
    runner: "GitHub-hosted Linux x86_64 runner, 4 CPUs, one worker per checker",
    /** /methodology/: "treat differences of less than about 20% as noise". */
    noisePercent: 20,
    /** Raw JSON: `'timeout': 300.0, 'memory_mb': 8192`. */
    timeoutSeconds: 300,
    /**
     * The six timed checkers, in the order of total CPU time (/performance/:
     * "ttla 83.7 s tlx 140.5 s Manyan 277.1 s everystate 483.8 s WarpSpec 944.4 s
     * TLC 2379.1 s"; overview "N of 158"; /performance/ "Median peak memory").
     * CPU recomputed from raw `cpu_seconds`. Order is by this one
     * column only; the Arena itself is "not a leaderboard" and sorts by defects.
     */
    checkers: [
      { id: "ttla", name: "ttla", cpuSeconds: 83.7, solved: 158, medianPeakMemoryMb: 25 },
      { id: "tlx", name: "tlx", cpuSeconds: 140.5, solved: 157, medianPeakMemoryMb: 76 },
      { id: "manyan", name: "Manyan", cpuSeconds: 277.1, solved: 158, medianPeakMemoryMb: 25 },
      { id: "everystate", name: "everystate", cpuSeconds: 483.8, solved: 158, medianPeakMemoryMb: 25 },
      { id: "warpspec", name: "WarpSpec", cpuSeconds: 944.4, solved: 156, medianPeakMemoryMb: 38 },
      { id: "tlc", name: "TLC", cpuSeconds: 2379.1, solved: 157, medianPeakMemoryMb: 219 },
    ],
    /**
     * Derived here from the Arena's raw results/examples/*.json (not an
     * Arena figure): on the 154 shared models, tlx used less CPU than ttla on 19
     * models and Manyan on 14 (margin > 0.05 s). "Lowest total", never "fastest
     * on every model".
     */
    modelsWhereRivalUsedLessCpu: { tlx: 19, manyan: 14 },
    /**
     * /conformance/ and results/conformance/ttla.json `counts` (rev 26669a8):
     * 9,301 modules, 9,259 agree (99.5%), 39 crash, 3 error-disputed, all
     * unresolved, 0 judged against ttla.
     */
    conformance: { modules: 9301, agreed: 9259, agreePercent: 99.5, crashes: 39, unresolvedDisputes: 3, disputesAgainstTtla: 0 },
    /**
     * Arena overview, default row order ("Rows are ordered by defects, then unresolved disputes"),
     * checked 2026-12-15: Manyan, tlx, WarpSpec, everystate, ttla, TLC, tla-rs. Seven checkers are
     * listed; six are timed (tla-rs is not). Stated on the site so the CPU table is never read as
     * the Arena's own ordering.
     */
    defaultOrder: { position: 5, checkersListed: 7, timedCheckers: 6 },
  },
  /**
   * TLA+ Foundation FuzzTLA (tlaplus/model-checker-hardening),
   * `gh api …/contents/findings/ttla/ttla-00N.md` on main and `gh pr view`,
   * checked 2026-12-15.
   */
  fuzztla: {
    repoUrl: FUZZTLA_REPO,
    findingsUrl: FUZZTLA_FINDINGS_URL,
    harnessConfigUrl: `${FUZZTLA_REPO}/blob/main/generic/ttla.toml`,
    /** generic/ttla.toml added in PR #479, merged 2026-12-10. */
    harnessPr: 479,
    includedSince: "2026-12-10",
    /** ttla-001 … ttla-010, every file `state: closed`. */
    filed: 10,
    closed: 10,
    /** ttla-001, -007, -009 closed 2026-12-11 (commit 9a10684, "fixed in ttla v0.11.0"). */
    earlyFixes: 3,
    earlyFixVersion: "0.11.0",
    /** ttla-002…006, -008, -010 closed 2026-12-15 by the FuzzTLA maintainer after a recheck with v0.12.1 (commit 3dfe05e, PR #547). */
    lateFixes: 7,
    /** The release the last seven fixes shipped in. A literal on purpose: it must not move when FACTS.version does. */
    closedAsOfVersion: "0.12.1",
    /** PR #542 "build: pin ttla 21b9ac6f0030 (v0.12.1) and Zig 0.17.1", merged 2026-12-15. */
    pinPr: 542,
    /** PR #547 "Triage findings against the newer versions", merged 2026-12-15. */
    triagePr: 547,
    closedDate: "2026-12-15",
  },
  /**
   * Online TraceSession.push(): ../BENCHMARKS.md:119-124 and tools/dst_sim_demo.zig
   * (checked 2026-12-15). Self-reported, native Zig API, no raw log
   * committed. Does NOT apply to WASM.
   */
  traceSession: {
    microsecondsPerPush: 9.13,
    pushes: 11000,
    wallMs: 100.44,
    pushesPerSecond: 109518,
    rssDeltaKiB: 0,
    conditions: "native Zig, 8-vCPU Linux VM, 2026-12-13",
  },
  /** docs/EMBEDDING.md:21-215, include/, npm `@tiger-tla/core` (checked 2026-12-15). */
  sdk: {
    npmPackage: SDK_NPM,
    cliNpmPackage: CLI_NPM,
    /** Shipped bindings. */
    languages: ["C11", "C++17", "Zig", "JavaScript (WebAssembly)"],
    /** Docs recipes through the C ABI, not shipped bindings (README:138). */
    ffiRecipes: ["Rust", "Go"],
    cAbiVersion: 1,
    /** `engines.node` of both npm packages. */
    nodeMin: 20,
  },
  /** WebAssembly modules (checked 2026-12-15). */
  wasm: {
    /** Playground `tiger-tla.wasm`: `memory`, `__stack_pointer` and 7 functions, 0 imports. */
    playgroundExports: 9,
    /** `@tiger-tla/core`: `memory`, `__stack_pointer` and 12 functions, 0 imports. */
    coreExports: 14,
    coreFunctionExports: 12,
    imports: 0,
  },
  /** ../src/mcp.zig `tools_list_json`; live `tools/list`. */
  mcp: {
    tools: 8,
    toolNames: ["sany_parse", "sany_symbol", "tlc_smoke", "tlc_explore", "tlc_check", "ttla_conform", "ttla_observe", "ttla_explain"],
  },
  /** ../src/dap.zig:42,63,2414-2426: `ttla debug` listens on TCP 127.0.0.1:4712 unless `--stdio` (checked 2026-12-15). */
  debugger: { host: "127.0.0.1", port: 4712 },
  platforms: {
    /** src/jit_x64.zig:27 (x86_64 and linux); src/jit_a64.zig:25-26 (aarch64 and macos or linux). Elsewhere bytecode is interpreted. */
    jit: ["x86_64 Linux", "ARM64 macOS", "ARM64 Linux"],
    /** v0.12.1 release assets (`gh api …/releases`, checked 2026-12-15). No Windows ARM64, no BSD. */
    releases: [
      { label: "macOS ARM64", asset: "tiger-tla-aarch64-macos.tar.gz" },
      { label: "macOS x86_64", asset: "tiger-tla-x86_64-macos.tar.gz" },
      { label: "Linux x86_64 (musl, static)", asset: "tiger-tla-x86_64-linux-musl.tar.gz" },
      { label: "Linux ARM64 (musl)", asset: "tiger-tla-aarch64-linux-musl.tar.gz" },
      { label: "Windows x86_64", asset: "tiger-tla-x86_64-windows.zip" },
      { label: "WebAssembly (wasm32)", asset: "tiger-tla-wasm32.tar.gz" },
    ],
    /** The other v0.12.1 assets: shared and static libtiger_tla for glibc Linux, and the checksum file (checked 2026-12-15). */
    libraryArchives: [
      { label: "Linux ARM64 library (glibc)", asset: "tiger-tla-sdk-aarch64-linux-gnu.tar.gz" },
      { label: "Linux x86_64 library (glibc)", asset: "tiger-tla-sdk-x86_64-linux-gnu.tar.gz" },
    ],
    checksums: "SHA256SUMS.txt",
  },
  limits: {
    /** src/liveness.zig:31 `const product_max: u64 = 1 << 31;` */
    livenessProductNodes: 2 ** 31,
    /** src/bitpack_bfs.zig:16 `workers_max: u32 = 8`; general tier up to 16. */
    bitpackWorkersMax: 8,
    generalWorkersMax: 16,
  },
  /**
   * Old evidence, kept only for the benchmarks article, always under its own
   * provenance label. Never present these next to the Arena numbers as the same
   * kind of evidence, and never as a current-version result.
   */
  history: {
    /**
     * bench/PROGRESSION.md run 17 `w29-full-gates-aot`; raw artifact
     * bench/runs/2026-12-09_202004_w29-full-gates-aot.json records
     * `"git_sha": "1b071db", "git_dirty": true`, i.e. a dirty tree before the
     * v0.10.1 tag. ../BENCHMARKS.md:19-30 labels it v0.10.1.
     */
    selfBenchRun17: {
      label: "self-run, 2026-12-09, pre-v0.10.1 build, one 8-vCPU VM, 8 workers",
      date: "2026-12-09",
      runId: "w29-full-gates-aot",
      buildRevision: "1b071db",
      versionLabel: "v0.10.1",
      host: "8-vCPU AMD EPYC Linux VM, 16 GB RAM",
      method: "median of 3 runs, 8 workers, identical configs",
      workers: 8,
      suite2Models: 12,
      quickSuiteMs: 51.2,
      quickSuiteRamMb: 17.2,
      quickSuiteTlcMs: 8461.8,
      quickSuiteTlcRamGb: 1.26,
      suite2Seconds: 3.46,
      suite2Ms: 3463.7,
      suite2RamMb: 227,
      geomeanVsTlc: 27.5,
      warpspecWarmSeconds: 2.83,
      warpspecWarmRamMb: 328,
      warpspecColdSeconds: 57.9,
    },
    /**
     * bench/GPU_PROGRESSION.md run 2 `w29-metal-opt` (2026-12-09T20:18:56Z), same
     * build 1b071db as run 17, median of 3, 10/10 exact parity with CPU BFS.
     */
    selfBenchGpuRun2: {
      label: "self-run, 2026-12-09, pre-v0.10.1 build, one Apple M4 Max (40 GPU cores), Metal 3.1",
      date: "2026-12-09",
      runId: "w29-metal-opt",
      buildRevision: "1b071db",
      host: "Apple M4 Max (40 GPU cores), macOS ARM64, Metal 3.1",
    },
    /**
     * FuzzTLA docs/reports/corpus105-ttla-pbt.md (PR #516, merged 2026-12-11):
     * ttla a4fd43b = v0.10.1 vs TLC 308bdb6.
     */
    corpus105: {
      version: "0.10.1",
      revision: "a4fd43b",
      pr: 516,
      modules: 256751,
      bothPass: 62110,
      bothCounterexample: 58371,
      ttlaWorkerMinutes: 472,
      tlcWorkerMinutes: 4327,
      unattributedDeviations: 94,
      livenessFailures: 19,
    },
    /** docs/EMBEDDING.md:8, ../BENCHMARKS.md:124: batch validation measured on v0.12.0 with Zig 0.16.0 (host stated as 4-vCPU and 8-vCPU in two places). */
    batchValidation: {
      version: "0.12.0",
      zig: "0.16.0",
      traces: 10000,
      ms: 434,
      microsecondsPerTrace: 43.4,
      rssDeltaKiB: 0,
    },
  },
} as const;

type ArenaCheckerId = (typeof FACTS.arena.checkers)[number]["id"];

const en = (n: number): string => n.toLocaleString("en-US", { maximumFractionDigits: 2 });

function arenaChecker(id: ArenaCheckerId): (typeof FACTS.arena.checkers)[number] {
  const found = FACTS.arena.checkers.find((c) => c.id === id);
  if (found === undefined) throw new Error(`facts: unknown Arena checker ${id}`);
  return found;
}

const MONTHS = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
] as const;

function longDate(iso: string): string {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso);
  if (m === null) throw new Error(`facts: not an ISO date: ${iso}`);
  const month = MONTHS[Number(m[2]) - 1];
  if (month === undefined) throw new Error(`facts: bad month in ${iso}`);
  return `${Number(m[3])} ${month} ${m[1]}`;
}

/** One install path as a summary renders it (/index.md, /llms-full.txt, the Worker's home HTML). */
interface Installer {
  readonly id: ChannelId;
  readonly label: string;
  /** One line, or the snippet (several lines) for a channel that has no command. */
  readonly command: string;
  /** The channel's note: `code` in backticks, `[label](/path)` links. */
  readonly note?: string;
}

/** A live channel that is an install tab. */
type TabChannel = Channel & { readonly tab: ChannelTab };

const isLive = (channel: Channel): boolean => channel.status === "live";

export const fmt = {
  /** "v0.12.1" */
  version: (): string => `v${FACTS.version}`,
  /** "0.11.0" with a v: "v0.11.0" */
  arenaMeasuredVersion: (): string => `v${FACTS.arena.measuredVersion}`,
  /** "83.7 s" for ttla; "2,379.1 s" for TLC. */
  arenaCpu: (id: ArenaCheckerId = "ttla"): string => fmt.seconds(arenaChecker(id).cpuSeconds),
  /** "25 MB" */
  arenaMemory: (id: ArenaCheckerId = "ttla"): string => fmt.megabytes(arenaChecker(id).medianPeakMemoryMb),
  /** "158/158" */
  arenaSolved: (id: ArenaCheckerId = "ttla"): string => `${arenaChecker(id).solved}/${FACTS.arena.examplesTotal}`,
  /** "14 December 2026" */
  arenaDate: (): string => longDate(FACTS.arena.runDate),
  /** "28×": TLC total CPU / ttla total CPU, rounded down. Our division, not an Arena figure: always label it so. */
  arenaTimesLessCpuThanTlc: (): string =>
    `${Math.floor(arenaChecker("tlc").cpuSeconds / arenaChecker("ttla").cpuSeconds)}×`,
  /** "99.5%" */
  arenaAgreement: (): string => `${FACTS.arena.conformance.agreePercent}%`,
  /** "2,379.1 s" */
  seconds: (n: number): string => `${en(n)} s`,
  /** "25 MB" */
  megabytes: (n: number): string => `${en(n)} MB`,
  /** "9.13 µs" */
  microseconds: (n: number): string => `${en(n)} µs`,
  /** "11,000" */
  count: (n: number): string => en(n),
  /** "9.13 µs per push" */
  traceSessionPush: (): string => `${fmt.microseconds(FACTS.traceSession.microsecondsPerPush)} per push`,
  /** "C11, C++17, Zig and JavaScript (WebAssembly)" */
  sdkLanguages: (): string => {
    const l = FACTS.sdk.languages;
    return `${l.slice(0, -1).join(", ")} and ${l[l.length - 1]}`;
  },
  /** "x86_64 Linux, ARM64 macOS and ARM64 Linux" */
  jitPlatforms: (): string => {
    const p = FACTS.platforms.jit;
    return `${p.slice(0, -1).join(", ")} and ${p[p.length - 1]}`;
  },
  /** "127.0.0.1:4712" */
  debuggerAddress: (): string => `${FACTS.debugger.host}:${FACTS.debugger.port}`,
  /** "https://github.com/tlaplus/model-checker-hardening/pull/542" */
  fuzztlaPrUrl: (pr: number): string => `${FACTS.fuzztla.repoUrl}/pull/${pr}`,
  /** The channel with this id, live or pending (throws on an unknown id). */
  channel: (id: ChannelId): Channel => channelById(id),
  /** Live channels in display order, optionally one group of /downloads. Pending ones never appear. */
  liveChannels: (group?: ChannelGroup): ReadonlyArray<Channel> =>
    FACTS.channels.filter((channel) => isLive(channel) && (group === undefined || channel.group === group)),
  /** The install tabs: live channels that are tabs, in tab order. */
  installTabs: (): ReadonlyArray<TabChannel> =>
    fmt
      .liveChannels()
      .filter((channel): channel is TabChannel => channel.tab !== undefined)
      .slice()
      .sort((a, b) => a.tab.order - b.tab.order),
  /**
   * The tab selected for a visitor: macOS Homebrew, Windows PowerShell, Linux Shell, anything else npm.
   * Throws if that channel stopped being a live tab or does not serve the system.
   */
  defaultChannelFor: (os: VisitorOs): ChannelId => {
    const id = DEFAULT_CHANNEL[os];
    const channel = fmt.installTabs().find((tab) => tab.id === id);
    if (channel === undefined) throw new Error(`facts: the default install tab for ${os} (${id}) is not a live tab`);
    if (os !== "other" && !channel.os.includes(os)) throw new Error(`facts: the default install tab for ${os} (${id}) does not serve ${os}`);
    return id;
  },
  /** "https://github.com/voiys/tiger-tla/releases/download/v0.12.1/<asset>" */
  releaseAssetUrl: (asset: string): string => `${FACTS.repo.url}/releases/download/v${FACTS.version}/${asset}`,
  /** Every live install path with a command or a snippet, in display order (the Action's snippet always pins `version:`). */
  installers: (): ReadonlyArray<Installer> =>
    fmt.liveChannels().flatMap((channel): ReadonlyArray<Installer> => {
      const note = channel.note === undefined ? {} : { note: channel.note };
      const command = channel.commands[0] ?? channel.snippet?.code;
      return command === undefined ? [] : [{ id: channel.id, label: channel.label, command, ...note }];
    }),
  /** GitHub Actions step with `with: version:` pinned explicitly to the release tag. */
  actionSnippet: (spec?: string, args?: string): string => actionSnippet(spec, args),
  /** "All 10 findings FuzzTLA filed against ttla are closed (as of v0.12.1)." */
  fuzztlaLine: (): string =>
    `All ${FACTS.fuzztla.filed} findings FuzzTLA filed against ttla are closed (as of v${FACTS.fuzztla.closedAsOfVersion}).`,
  /** "3 December 2026" */
  longDate: (iso: string): string => longDate(iso),
  /** "six" for 6: small counts in prose. Throws above twelve so a large number is never spelled. */
  word: (n: number): string => {
    const words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"] as const;
    const w = words[n];
    if (!Number.isInteger(n) || w === undefined) throw new Error(`facts: no word for ${n}`);
    return w;
  },
  /** "2³¹" for 2 ** 31. Throws when n is not a power of two. */
  powerOfTwo: (n: number): string => {
    const exp = Math.log2(n);
    if (!Number.isInteger(exp)) throw new Error(`facts: ${n} is not a power of two`);
    const sup = "⁰¹²³⁴⁵⁶⁷⁸⁹";
    return `2${[...String(exp)].map((d) => sup[Number(d)]).join("")}`;
  },
} as const;

/**
 * Ready-made sentences that are literally true, built from FACTS, so the Worker
 * HTML, /index.md, /llms*.txt, /skill.md and the OG cards say the same thing in
 * the same words (DESIGN.md §7).
 */
const ttlaArena = arenaChecker("ttla");
const tlcArena = arenaChecker("tlc");
const tlxArena = arenaChecker("tlx");

const HEADLINE = "The fastest TLA+ model checker.";
/** The hero's lead, design/COPY.md "Home" (the bold `ttla` is markup, not text). */
const LEAD =
  "One item left, two shoppers, and both get charged. ttla finds bugs like that. You write down the steps your app can take and a rule that must never break, in a small language called TLA+. ttla tries the steps in every order and shows you the shortest one that breaks the rule.";

export const CLAIMS = {
  /**
   * The H1 (design/COPY.md "House rules"). The headline claim, in the project's own voice. It always
   * sits near a link to the benchmarks (`benchmarkPointer`). Never "#1 on the
   * Arena" or "ranked first": the Arena does not rank. Summaries (home, cards,
   * meta, /llms.txt, /skill.md) carry no Arena numerals; the numbers live on
   * /docs/explanation/benchmarks.
   */
  headline: HEADLINE,
  /** The second line of the H1 (design/COPY.md "Home"). */
  subhead: "One binary, no Java.",
  /** The hero's lead. */
  lead: LEAD,
  /** The link under the lead; it goes to the benchmarks. */
  benchmarkPointer: "Don't take our word for it. Check the benchmarks.",
  /** The headline plus the lead: the top of /llms.txt, /index.md and the Worker HTML. */
  description: `${HEADLINE} ${LEAD}`,
  /** The home page's meta description (143 characters). */
  metaDescription:
    "The fastest TLA+ model checker. One binary, no Java. It tries your app's steps in every order and shows the shortest one that breaks your rule.",
  /** The plain answer to "is it really the fastest", without numerals. Opens the benchmarks article. */
  fastestBasis: `On the TLA+ Arena, an independent benchmark, ttla used the lowest total CPU time of the ${fmt.word(FACTS.arena.checkers.length)} checkers it timed.`,
  /** The Arena result, with its date, measured version and conditions. Never a rank. */
  arena: `On the independent TLA+ Arena run of ${fmt.arenaDate()}, ttla used the lowest total CPU time of the six timed checkers: ${fmt.seconds(ttlaArena.cpuSeconds)} over the ${FACTS.arena.sharedModels} tlaplus/Examples models every timed checker solves (TLC: ${fmt.seconds(tlcArena.cpuSeconds)}; tlx: ${fmt.seconds(tlxArena.cpuSeconds)}). The run measured ttla ${FACTS.arena.measuredVersion}, not the current ${FACTS.version}.`,
  /** Conditions that must travel with any Arena number. */
  arenaConditions: `Conditions: ${FACTS.arena.runner}. The Arena treats differences under about ${FACTS.arena.noisePercent}% as noise.`,
  /** Results and memory, with the ties stated. */
  arenaResults: `ttla reached the recorded result on ${ttlaArena.solved} of ${FACTS.arena.examplesTotal} tlaplus/Examples models, as did Manyan and everystate. Its median peak memory was ${fmt.megabytes(ttlaArena.medianPeakMemoryMb)}, tied lowest with Manyan and everystate.`,
  /** Not fastest everywhere. */
  arenaPerModel: `It was not the lowest on every model: tlx used less CPU on ${FACTS.arena.modelsWhereRivalUsedLessCpu.tlx} of the ${FACTS.arena.sharedModels} models and Manyan on ${FACTS.arena.modelsWhereRivalUsedLessCpu.manyan}.`,
  /** The derived ratio, always attributed. */
  arenaRatio: `Dividing the Arena's two totals, ttla used ${fmt.arenaTimesLessCpuThanTlc()} less CPU than TLC on those models; the Arena itself publishes no ratios.`,
  /** Arena conformance. */
  arenaConformance: `In the same run ttla ${FACTS.arena.measuredVersion} gave TLC's result on ${fmt.count(FACTS.arena.conformance.agreed)} of ${fmt.count(FACTS.arena.conformance.modules)} generated modules. It crashed on ${FACTS.arena.conformance.crashes} where TLC reported an error, and ${FACTS.arena.conformance.unresolvedDisputes} disagreements are unresolved.`,
  /** How the Arena itself orders checkers, and where ttla sits on that ordering. */
  arenaOrdering: `The Arena orders checkers by confirmed defects, then by unresolved disputes. On that ordering ttla is ${FACTS.arena.defaultOrder.position}th of ${FACTS.arena.defaultOrder.checkersListed}.`,
  /** FuzzTLA status. */
  fuzztla: `ttla runs in the TLA+ Foundation's FuzzTLA differential-testing harness as a generic checker. All ${FACTS.fuzztla.filed} findings FuzzTLA filed against it are closed: ${FACTS.fuzztla.earlyFixes} fixed in v${FACTS.fuzztla.earlyFixVersion}, ${FACTS.fuzztla.lateFixes} fixed in v${FACTS.fuzztla.closedAsOfVersion} and closed by the FuzzTLA maintainer on ${longDate(FACTS.fuzztla.closedDate)}.`,
  /** Single binary, static only where true. */
  binary: `One file with no runtime to install (static on Linux).`,
  /** JIT, qualified by platform. */
  jit: `On ${fmt.jitPlatforms()}, the general tier compiles actions to machine code; elsewhere it interprets bytecode.`,
  /** TraceSession throughput with its conditions. */
  traceSession: `TraceSession.push() took ${fmt.microseconds(FACTS.traceSession.microsecondsPerPush)} per step (${fmt.count(FACTS.traceSession.pushesPerSecond)} pushes/s, ${FACTS.traceSession.rssDeltaKiB} KiB RSS growth over ${fmt.count(FACTS.traceSession.pushes)} pushes; ${FACTS.traceSession.conditions}, self-reported).`,
  /** SDK languages, with Rust and Go stated as FFI recipes. */
  sdk: `Embed it from ${fmt.sdkLanguages()}; Rust and Go work through the C ABI.`,
} as const;

/** Kept for contracts.ts and the many existing importers. */
export { GITHUB_REPO_URL, SITE_VERSION } from "./facts/identity.ts";
