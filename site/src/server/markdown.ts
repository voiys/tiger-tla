/**
 * Markdown mirrors + `Accept: text/markdown` negotiation. Owned by P-06.
 * Exports (contracts.ts §10): wantsMarkdown, handleMarkdownRoute.
 *
 * src/worker.ts sends explicit `*.md` mirrors here directly and negotiable
 * page routes here when `wantsMarkdown` is true (adding `Vary: Accept`); the
 * responses below carry `Vary: Accept` themselves too, so the header is right
 * whichever way a request arrives.
 *
 * Negotiation (RFC 9110 §12.5.1, DESIGN_SPEC §1.4): a representation's
 * quality is the q of the MOST SPECIFIC media range that matches it
 * (`type/subtype` beats `type/*` beats `* /*`), not the highest q of any match.
 * Only EXPLICIT ranges (`type/subtype`, specificity >= 2) take part: a client
 * that names `text/markdown` and reaches HTML only through a wildcard has said
 * which one it wants. HTML's quality is that of an explicit `text/html`, or of
 * an explicit `application/xhtml+xml` when `text/html` is not refused (`q=0`
 * on `text/html` means no HTML, and no other range can revive it). Markdown
 * wins when it is explicit with q > 0 and HTML is absent, refused, of lower
 * quality, or of equal quality from a less specific range. So:
 *   `text/markdown, * /*`                              -> Markdown
 *   `text/markdown;q=1.0, * /*;q=0.5`                  -> Markdown
 *   `text/markdown;q=0.5, * /*;q=0.8`                  -> Markdown (HTML only via wildcard)
 *   `text/markdown;q=0.8, text/html;q=0, * /*`         -> Markdown (HTML refused)
 *   `text/markdown, text/html;q=0.8`                   -> Markdown
 *   `text/html,application/xhtml+xml,* /*;q=0.8`       -> HTML (browsers never name Markdown)
 *   `text/markdown;q=0.1, text/html`                   -> HTML
 *   `text/markdown, text/html` (exact tie)             -> HTML
 *   no Accept, `* /*`, `text/*`                        -> HTML
 */
import {
  LEARN_CHAPTER_SLUGS,
  SITE_TITLES,
  fallbackTitleForRoute,
  markdownPathFor,
  sitePathFor,
  type DocQuadrant,
  type HandleMarkdownRoute,
  type SiteRoute,
  type WantsMarkdown,
} from "../contracts.ts";
import { SITE_DESCRIPTION } from "../content/agent/facts.ts";
import {
  AGENT_CALLOUT,
  QUADRANT_TITLES,
  chapterMarkdown,
  chapterTitle,
  docMarkdown,
  docsIndexMarkdown,
  findChapter,
  homeMarkdown,
  learnIndexMarkdown,
  playgroundMarkdown,
} from "../content/agent/pages.ts";
import { loadPresetCatalog } from "../content/agent/presets.ts";
import { DOCS_CATALOG } from "../content/docs/index.ts";

// ----------------------------------------------------------------------------
// Accept negotiation
// ----------------------------------------------------------------------------

interface MediaRange {
  readonly type: string;
  readonly subtype: string;
  readonly q: number;
  /** 0 = `* /*`, 1 = `type/*`, 2 = `type/subtype`, 3 = `type/subtype;param` */
  readonly specificity: number;
}

const parseQ = (raw: string): number => {
  // RFC 9110 qvalue: 0, 0.x{1,3}, 1, 1.0{1,3}. Anything else is treated as 0 (not acceptable).
  if (!/^(0(\.\d{0,3})?|1(\.0{0,3})?)$/.test(raw)) return 0;
  return Number.parseFloat(raw);
};

export const parseAccept = (header: string): ReadonlyArray<MediaRange> => {
  const ranges: Array<MediaRange> = [];
  for (const part of header.split(",")) {
    const [rawRange = "", ...params] = part.split(";").map((piece) => piece.trim());
    const slash = rawRange.indexOf("/");
    if (slash <= 0 || slash === rawRange.length - 1) continue;
    const type = rawRange.slice(0, slash).toLowerCase();
    const subtype = rawRange.slice(slash + 1).toLowerCase();
    if (type === "*" && subtype !== "*") continue;
    let q = 1;
    let extraParams = 0;
    for (const param of params) {
      const eq = param.indexOf("=");
      const key = (eq === -1 ? param : param.slice(0, eq)).trim().toLowerCase();
      if (key === "") continue;
      if (key === "q") {
        q = parseQ(param.slice(eq + 1).trim());
        break; // parameters after q are accept-ext, not media-type parameters
      }
      extraParams += 1;
    }
    const specificity = type === "*" ? 0 : subtype === "*" ? 1 : extraParams > 0 ? 3 : 2;
    ranges.push({ type, subtype, q, specificity });
  }
  return ranges;
};

/** Quality of one representation: the q of the most specific matching range (or none). */
const qualityOf = (ranges: ReadonlyArray<MediaRange>, type: string, subtype: string): { q: number; specificity: number } | null => {
  let best: MediaRange | null = null;
  for (const range of ranges) {
    const matches = (range.type === "*" || range.type === type) && (range.subtype === "*" || range.subtype === subtype);
    if (!matches) continue;
    if (best === null || range.specificity > best.specificity || (range.specificity === best.specificity && range.q > best.q)) best = range;
  }
  return best === null ? null : { q: best.q, specificity: best.specificity };
};

type Quality = { readonly q: number; readonly specificity: number };

/** Quality of `type/subtype` when the most specific matching range names it exactly; else null. */
const explicitQuality = (ranges: ReadonlyArray<MediaRange>, type: string, subtype: string): Quality | null => {
  const quality = qualityOf(ranges, type, subtype);
  return quality !== null && quality.specificity >= 2 ? quality : null;
};

const better = (a: Quality | null, b: Quality | null): Quality | null => {
  if (a === null) return b;
  if (b === null) return a;
  return b.q > a.q || (b.q === a.q && b.specificity > a.specificity) ? b : a;
};

/** Pure form of wantsMarkdown for tests and other callers. */
export const prefersMarkdown = (accept: string | null): boolean => {
  if (accept === null || accept.trim() === "") return false;
  const ranges = parseAccept(accept);
  const markdown = better(explicitQuality(ranges, "text", "markdown"), explicitQuality(ranges, "text", "x-markdown"));
  // Only an explicit text/markdown range opts in; wildcards alone never do.
  if (markdown === null || markdown.q === 0) return false;
  const textHtml = explicitQuality(ranges, "text", "html");
  if (textHtml !== null && textHtml.q === 0) return true; // HTML explicitly refused
  const html = better(textHtml, explicitQuality(ranges, "application", "xhtml+xml"));
  if (html === null || html.q === 0) return true;
  if (markdown.q !== html.q) return markdown.q > html.q;
  return markdown.specificity > html.specificity;
};

export const wantsMarkdown: WantsMarkdown = (request) => prefersMarkdown(request.headers.get("accept"));

// ----------------------------------------------------------------------------
// Responses
// ----------------------------------------------------------------------------

export const CONTENT_SIGNAL = "ai-train=yes, search=yes, ai-input=yes";

export const estimateMarkdownTokens = (body: string): string => String(Math.max(1, Math.ceil(body.length / 4)));

/** RFC 8288 Link header advertising agent discovery endpoints (+ optional Markdown mirror). */
export const buildAgentLinkHeader = (origin: string, markdownAlternatePath?: string): string =>
  [
    ...(markdownAlternatePath === undefined
      ? []
      : [`<${origin}${markdownAlternatePath}>; rel="alternate"; type="text/markdown"`]),
    `<${origin}/llms.txt>; rel="describedby"; type="text/plain"`,
    `<${origin}/.well-known/agent-skills/index.json>; rel="describedby"; type="application/json"`,
  ].join(", ");

const markdownResponse = (status: 200 | 404, body: string, origin: string): Response =>
  new Response(body, {
    status,
    headers: {
      "content-type": "text/markdown; charset=utf-8",
      "cache-control": status === 200 ? "public, max-age=300" : "no-store",
      vary: "Accept",
      "x-content-type-options": "nosniff",
      "x-markdown-tokens": estimateMarkdownTokens(body),
      "content-signal": CONTENT_SIGNAL,
      link: buildAgentLinkHeader(origin),
    },
  });

/** YAML double-quoted scalar (JSON strings are valid YAML). */
const yaml = (value: string): string => JSON.stringify(value);

const markdownDocument = (
  origin: string,
  route: SiteRoute,
  fields: { readonly title: string; readonly heading: string; readonly description: string; readonly body: string },
): string => {
  const canonical = `${origin}${sitePathFor(route)}`;
  const mirror = markdownPathFor(route);
  return [
    "---",
    `title: ${yaml(fields.title)}`,
    `description: ${yaml(fields.description.replace(/\s+/g, " ").trim())}`,
    `canonical: ${yaml(canonical)}`,
    ...(mirror === null ? [] : [`markdown: ${yaml(`${origin}${mirror}`)}`]),
    `llms: ${yaml(`${origin}/llms.txt`)}`,
    "---",
    "",
    `# ${fields.heading}`,
    "",
    AGENT_CALLOUT,
    "",
    fields.body.trim(),
    "",
  ].join("\n");
};

const notFound = (origin: string, path: string): Response =>
  markdownResponse(
    404,
    [
      "---",
      `title: ${yaml(SITE_TITLES.notFound)}`,
      "status: 404",
      "---",
      "",
      "# Not found",
      "",
      `Nothing lives at \`${path.replace(/`/g, "")}\`. Every page is listed in ${origin}/llms.txt.`,
      "",
    ].join("\n"),
    origin,
  );

const findDoc = (quadrant: DocQuadrant, slug: string) => DOCS_CATALOG.find((doc) => doc.quadrant === quadrant && doc.slug === slug);

export const handleMarkdownRoute: HandleMarkdownRoute = async (edge, route) => {
  const { origin } = edge;
  switch (route._tag) {
    case "Home":
      return markdownResponse(
        200,
        markdownDocument(origin, route, { title: SITE_TITLES.home, heading: "tiger-tla", description: SITE_DESCRIPTION, body: homeMarkdown(origin) }),
        origin,
      );
    case "LearnIndex":
      return markdownResponse(
        200,
        markdownDocument(origin, route, {
          title: SITE_TITLES.learnIndex,
          heading: "Learn TLA+ interactively",
          description: `Learn TLA+ in ${LEARN_CHAPTER_SLUGS.length} interactive chapters, checked live in your browser by the tiger-tla model checker.`,
          body: learnIndexMarkdown(origin),
        }),
        origin,
      );
    case "LearnChapter": {
      const chapter = findChapter(route.slug);
      return markdownResponse(
        200,
        markdownDocument(origin, route, {
          title: chapter === undefined ? fallbackTitleForRoute(route) : SITE_TITLES.chapter(chapter.title),
          heading: chapterTitle(route.slug),
          description: chapter === undefined ? `${chapterTitle(route.slug)} of the Learn TLA+ course.` : `${chapter.subtitle} ${chapter.directAnswerLead}`,
          body: chapterMarkdown(origin, route.slug),
        }),
        origin,
      );
    }
    case "DocsIndex":
      return markdownResponse(
        200,
        markdownDocument(origin, route, {
          title: SITE_TITLES.docsIndex,
          heading: "tiger-tla documentation",
          description: "Tutorials, how-to guides, reference and explanation for tiger-tla.",
          body: docsIndexMarkdown(origin),
        }),
        origin,
      );
    case "DocsArticle": {
      const doc = findDoc(route.quadrant, route.slug);
      if (doc === undefined) return notFound(origin, markdownPathFor(route) ?? sitePathFor(route));
      return markdownResponse(
        200,
        markdownDocument(origin, route, {
          title: SITE_TITLES.doc(doc.title),
          heading: doc.title,
          description: `${QUADRANT_TITLES[doc.quadrant]}: ${doc.description}`,
          body: docMarkdown(origin, doc),
        }),
        origin,
      );
    }
    case "Playground": {
      const catalog = await loadPresetCatalog(edge.env, edge.request.url);
      // The Markdown mirror documents the whole playground; ?preset= only changes the HTML page.
      const page: SiteRoute = { _tag: "Playground" };
      return markdownResponse(
        200,
        markdownDocument(origin, page, {
          title: SITE_TITLES.playground,
          heading: "TLA+ playground",
          description: `Model-check TLA+ in your browser with the real tiger-tla checker as WebAssembly. ${catalog.presets.length} presets.`,
          body: playgroundMarkdown(origin, catalog),
        }),
        origin,
      );
    }
    case "SharedPlayground":
      return notFound(origin, sitePathFor(route));
    case "NotFound":
      return notFound(origin, route.path);
  }
};
