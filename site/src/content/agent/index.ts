/**
 * Agent-facing text: /skill.md, /llms.txt, /llms-full.txt. Owned by P-06.
 * Exports (contracts.ts §10): SKILL_MD, buildLlmsTxt(origin), buildLlmsFullTxt(origin).
 *
 * Both indexes are composed per request from SKILL_MD, LEARN_CHAPTERS and
 * DOCS_CATALOG (via ./pages.ts), so they can never drift from the site.
 */
import { GITHUB_REPO_URL, LEARN_CHAPTER_SLUGS, SITE_VERSION, type BuildAgentText } from "../../contracts.ts";
import { TAGLINE } from "./facts.ts";
import {
  QUADRANT_TITLES,
  chapterMarkdown,
  chapterTitle,
  docMarkdown,
  docsInOrder,
  findChapter,
  homeMarkdown,
} from "./pages.ts";
import { SKILL_MD } from "./skill.ts";

export { SKILL_MD } from "./skill.ts";

export const AGENT_SKILLS_SCHEMA = "https://schemas.agentskills.io/discovery/0.2.0/schema.json";

const SKILL_DESCRIPTION =
  "Use when writing, model checking, debugging or proving TLA+ or PlusCal specs (.tla, .cfg), validating execution traces against a spec, or running TLC-style checks locally or in CI without Java.";

let skillDigestPromise: Promise<string> | undefined;

const computeSkillDigest = (): Promise<string> => {
  if (skillDigestPromise === undefined) {
    const bytes = new TextEncoder().encode(SKILL_MD);
    skillDigestPromise = crypto.subtle.digest("SHA-256", bytes).then((buf) => {
      const hex = [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
      return `sha256:${hex}`;
    });
  }
  return skillDigestPromise;
};

/** RFC 8615 Agent Skills Discovery catalog (/.well-known/agent-skills/index.json). */
export const buildAgentSkillsIndex = async (origin: string): Promise<string> => {
  const digest = await computeSkillDigest();
  return `${JSON.stringify(
    {
      $schema: AGENT_SKILLS_SCHEMA,
      skills: [
        {
          name: "tiger-tla",
          type: "skill-md",
          description: SKILL_DESCRIPTION,
          url: `${origin}/skill.md`,
          digest,
        },
      ],
    },
    null,
    2,
  )}\n`;
};

const DOC_ORDER = ["tutorials", "guides", "reference", "explanation"] as const;

/** Svelte-style curated index: one line per page, Markdown links only. */
export const buildLlmsTxt: BuildAgentText = (origin) =>
  [
    "# tiger-tla",
    "",
    `> ${TAGLINE} Version ${SITE_VERSION}, MIT licensed. Every page below is Markdown; every HTML page also answers \`Accept: text/markdown\`.`,
    "",
    "## Start here",
    "",
    `- [skill.md](${origin}/skill.md): cold-start skill for coding agents (install, commands, flags, -json contract, exit codes, check loop, pitfalls)`,
    `- [Agent Skills index](${origin}/.well-known/agent-skills/index.json): RFC 8615 discovery catalog with SHA-256 digest`,
    `- [llms-full.txt](${origin}/llms-full.txt): this whole site in one file`,
    `- [Home](${origin}/index.md): what tiger-tla is, install, commands, exit codes, benchmarks`,
    "",
    "## Learn TLA+ (interactive course)",
    "",
    `- [Course overview](${origin}/learn.md)`,
    ...LEARN_CHAPTER_SLUGS.map((slug) => {
      const chapter = findChapter(slug);
      return `- [${chapterTitle(slug)}](${origin}/learn/${slug}.md)${chapter === undefined ? "" : `: ${chapter.subtitle}`}`;
    }),
    "",
    "## Docs",
    "",
    `- [Docs overview](${origin}/docs.md)`,
    ...DOC_ORDER.flatMap((quadrant) =>
      docsInOrder(quadrant).map((doc) => `- [${doc.title}](${origin}${doc.path}.md) (${QUADRANT_TITLES[quadrant]}): ${doc.description}`),
    ),
    "",
    "## Optional",
    "",
    `- [Playground guide and all presets](${origin}/playground.md)`,
    `- [Source code](${GITHUB_REPO_URL})`,
    `- [Sitemap](${origin}/sitemap.xml)`,
    "",
  ].join("\n");

const part = (origin: string, path: string, title: string, body: string): string =>
  [`<!-- source: ${origin}${path} -->`, "", `# ${title}`, "", body.trim(), ""].join("\n");

/** The whole corpus for single-fetch RAG: skill, home, all chapters, all docs. */
export const buildLlmsFullTxt: BuildAgentText = (origin) => {
  const docs = DOC_ORDER.flatMap((quadrant) => docsInOrder(quadrant));
  return [
    `# tiger-tla: complete documentation (v${SITE_VERSION})`,
    "",
    `> Generated from the live site at ${origin}. Sections are separated by \`<!-- source: URL -->\` comments. Index: ${origin}/llms.txt`,
    "",
    // Drop the skill's frontmatter and its own `# tiger-tla` H1: part() supplies the heading.
    part(origin, "/skill.md", "Agent skill (skill.md)", SKILL_MD.replace(/^---\n[\s\S]*?\n---\n+/, "").replace(/^# tiger-tla\n+/, "")),
    part(origin, "/", "tiger-tla", homeMarkdown(origin)),
    ...LEARN_CHAPTER_SLUGS.map((slug) => part(origin, `/learn/${slug}`, `Learn TLA+: ${chapterTitle(slug)}`, chapterMarkdown(origin, slug))),
    ...docs.map((doc) => part(origin, doc.path, `${doc.title} (${QUADRANT_TITLES[doc.quadrant]})`, docMarkdown(origin, doc))),
  ].join("\n");
};
