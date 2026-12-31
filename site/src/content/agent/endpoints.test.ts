/**
 * Regression checks on the machine endpoints (/skill.md, /.well-known/agent-skills/index.json, /llms.txt,
 * /llms-full.txt). Each test fails on the text it was written about. Run: `bun test src/content/agent`.
 */
import { describe, expect, test } from "bun:test";

import { EXIT_CODES } from "../docs/cli.ts";
import { buildAgentSkillsIndex, buildLlmsFullTxt, buildLlmsTxt, SKILL_ARCHIVE_PATH, SKILL_MD } from "./index.ts";
import { CLI_SUBCOMMANDS, EXIT_STATUS } from "./facts.ts";
import { docsIndexPage, homePage, learnIndexMarkdown, playgroundMarkdown } from "./pages.ts";
import { parsePresetCatalog } from "./presets.ts";

const ORIGIN = "https://tiger-tla.test";
const PRESET_SOURCE =
  'export const PRESET_GROUPS = [\n  {"id": "g", "label": "Group G"}\n];\nexport const PRESETS = [\n  {"id": "p", "group": "g", "name": "Preset P", "note": "what p shows", "tla": "---- MODULE P ----\\nVARIABLE x\\n====", "cfg": "INIT Init"}\n];\n';
const PRESETS = parsePresetCatalog(PRESET_SOURCE);

const frontMatter = (field: string): string | undefined => {
  const block = /^---\n([\s\S]*?)\n---\n/.exec(SKILL_MD)?.[1] ?? "";
  return new RegExp(`^${field}: (.+)$`, "m").exec(block)?.[1];
};

/** The text between a `<!-- source: URL -->` marker and the next one. */
const partOf = (full: string, path: string): string | undefined => {
  const marker = `<!-- source: ${ORIGIN}${path} -->`;
  const at = full.indexOf(marker);
  if (at === -1) return undefined;
  const next = full.indexOf("<!-- source: ", at + marker.length);
  return full.slice(at, next === -1 ? undefined : next);
};

describe("finding 1: one description for the skill", () => {
  test("the discovery index carries the sentence written in skill.md's front matter, and nothing restates it", async () => {
    const index = JSON.parse(await buildAgentSkillsIndex(ORIGIN)) as {
      skills: ReadonlyArray<{ name: string; type: string; description: string; url: string }>;
    };
    expect(index.skills).toHaveLength(1);
    expect(index.skills[0]?.description).toBe(frontMatter("description"));
    expect(index.skills[0]?.name).toBe(frontMatter("name"));
    expect(index.skills[0]?.type).toBe("archive");
    expect(index.skills[0]?.url).toBe(`${ORIGIN}${SKILL_ARCHIVE_PATH}`);
    // No second copy of the sentence (or a literal name/description) in the index builder's own source.
    const source = await Bun.file(new URL("./index.ts", import.meta.url)).text();
    expect(source).not.toContain(frontMatter("description") ?? "<missing>");
    expect(source).not.toMatch(/description:\s*"/);
    expect(source).not.toMatch(/name:\s*"tiger-tla"/);
  });
});

describe("finding 2: /llms-full.txt is the whole site", () => {
  const full = buildLlmsFullTxt(ORIGIN, PRESETS);

  test("it has the learn index, the docs index and the playground with its examples, each as its mirror's body", () => {
    expect(partOf(full, "/learn")).toContain(learnIndexMarkdown(ORIGIN).trim());
    expect(partOf(full, "/docs")).toContain(docsIndexPage(ORIGIN).body.trim());
    const playground = partOf(full, "/playground");
    expect(playground).toContain(playgroundMarkdown(ORIGIN, PRESETS).trim());
    expect(playground).toContain("Preset P");
  });

  test("every page /llms.txt calls a page of the site (learn, docs, playground, home, downloads) is a part of it", () => {
    const index = buildLlmsTxt(ORIGIN);
    expect(index).toContain("this whole site in one file");
    for (const mirror of ["/learn", "/docs", "/playground", "/downloads"]) {
      expect({ mirror, linked: index.includes(`${ORIGIN}${mirror}.md`), part: partOf(full, mirror) !== undefined }).toEqual({ mirror, linked: true, part: true });
    }
  });
});

describe("finding 3: the Home line names what the home page has", () => {
  const line = buildLlmsTxt(ORIGIN).split("\n").find((candidate) => candidate.startsWith("- [Home]")) ?? "";
  const body = homePage(ORIGIN).body;
  const headings = body.split("\n").filter((row) => /^#{2,3} /.test(row)).map((row) => row.replace(/^#+ /, "").toLowerCase());

  test("it does not promise an exit-code list the home page does not have", () => {
    expect(line).not.toMatch(/exit[- ]codes?/i);
    expect(headings.some((heading) => /exit/.test(heading))).toBe(false);
  });

  test("each part it lists is a section of the home mirror", () => {
    for (const [wording, heading] of [
      ["other commands", "other commands"],
      ["coming from TLC", "coming from tlc"],
      ["install", "install"],
    ] as const) {
      expect({ wording, inLine: line.includes(wording), inHome: headings.includes(heading) }).toEqual({ wording, inLine: true, inHome: true });
    }
  });
});

describe("finding 4: skill.md, the facts and the CLI reference agree with the binary", () => {
  const exitRow = (code: number): string => EXIT_CODES.find((entry) => entry.code === code)?.meaning ?? "";

  test("4a: explain takes a SLUG (error_codes.zig:793 `lookup_code`, :1163 `explain_usage`)", () => {
    expect(SKILL_MD).toContain("ttla explain <CODE|EXIT|SLUG|--list> [-json]");
    expect(CLI_SUBCOMMANDS.find((entry) => entry.usage.startsWith("ttla explain"))?.usage).toBe("ttla explain <CODE|EXIT|SLUG|--list> [-json]");
  });

  test("4b: exit 22 is the conform candidate-state limit or observe ambiguity, not a depth limit (conform.zig:55, :1761; cli_observe.zig)", () => {
    expect(SKILL_MD).toContain("| 22 | `conform` candidate state limit (`E5012`) or `observe` ambiguous log schema (`E5015`) |");
    expect(EXIT_STATUS.find((entry) => entry.code === 22)?.meaning).toBe(
      "conform: candidate state limit exceeded (-limit N); observe: log schema is ambiguous",
    );
    for (const text of [SKILL_MD, EXIT_STATUS.map((entry) => entry.meaning).join("\n"), exitRow(22)]) expect(text).not.toMatch(/depth limit/i);
    expect(exitRow(22)).toMatch(/limit/);
  });

  test("4c: exit 1 is a usage error or a `typecheck` type error (main.zig:2655) in skill.md, the facts and the CLI reference", () => {
    expect(SKILL_MD).toContain("| 1 | command-line usage error (or `typecheck` type error) |");
    expect(EXIT_STATUS.find((entry) => entry.code === 1)?.meaning).toContain("`typecheck` type error");
    expect(exitRow(1)).toContain("`typecheck`");
    expect(exitRow(1)).toMatch(/type error/);
  });
});
