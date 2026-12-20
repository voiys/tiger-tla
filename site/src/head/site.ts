/**
 * What every page's head shares: the JSON-LD the site describes itself with, the one-line meta
 * description, and `pageHeadFor`, which gives a route's page its canonical path,
 * its `.md` alternate and the defaults. Each page builds its own head from these (its `head.ts`)
 * and returns `pageHead(...)` (pageHead.ts) from its component's `head`.
 *
 *   head: ($) => pageHead(homeHead($.props.origin))
 *
 * Pure: values in, values out. Titles come only from SITE_TITLES and the pages' own copy modules;
 * descriptions carry no benchmark numerals.
 */
import { GITHUB_REPO_URL, markdownPathFor, sitePathFor, type SiteRoute } from "../contracts.ts";
import { SITE_DESCRIPTION } from "../content/agent/facts.ts";
import { FACTS } from "../facts.ts";
import type { PageHeadInput } from "./pageHead.ts";

export { SCHEMA } from "./notFound.ts";
import { SCHEMA } from "./notFound.ts";

/** Meta descriptions: one line, cut at a word boundary near 160 chars. */
export const metaDescription = (text: string, max = 160): string => {
  const flat = text.replace(/\s+/g, " ").trim();
  if (flat.length <= max) return flat;
  const cut = flat.slice(0, max - 1);
  const space = cut.lastIndexOf(" ");
  return `${(space > max * 0.6 ? cut.slice(0, space) : cut).replace(/[\s,;:.-]+$/, "")}…`;
};

/** "Learn TLA+ in eight chapters." -> "Learn TLA+ in eight chapters" (a name, not a sentence). */
export const plainHeading = (text: string): string => text.replace(/\.$/, "");

export const publisher = (origin: string) => ({ "@type": "Organization", name: "tiger-tla", url: `${origin}/` });

export const softwareApplication = (origin: string) => ({
  "@context": SCHEMA,
  "@type": "SoftwareApplication",
  name: "tiger-tla",
  url: `${origin}/`,
  description: SITE_DESCRIPTION,
  applicationCategory: "DeveloperApplication",
  operatingSystem: "macOS, Linux, Windows",
  softwareVersion: FACTS.version,
  license: FACTS.repo.licenseUrl,
  downloadUrl: FACTS.repo.releasesUrl,
  installUrl: `${origin}${sitePathFor({ _tag: "Downloads" })}`,
  sameAs: [GITHUB_REPO_URL],
  isAccessibleForFree: true,
  offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
  featureList: ["TLA+ model checking", "PlusCal translation", `LSP ${FACTS.lspVersion} language server`, "Trace validation", "Symbolic k-induction", "WebAssembly playground"],
});

export const webApplication = (origin: string, name: string, path: string, extra: Readonly<Record<string, unknown>> = {}) => ({
  "@context": SCHEMA,
  "@type": "WebApplication",
  name,
  url: `${origin}${path}`,
  applicationCategory: "DeveloperApplication",
  operatingSystem: "Any (web browser)",
  browserRequirements: "Requires JavaScript and WebAssembly",
  isAccessibleForFree: true,
  offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
  publisher: publisher(origin),
  ...extra,
});

export const breadcrumbList = (origin: string, items: ReadonlyArray<readonly [name: string, path: string]>) => ({
  "@context": SCHEMA,
  "@type": "BreadcrumbList",
  itemListElement: items.map(([name, path], index) => ({
    "@type": "ListItem",
    position: index + 1,
    name,
    item: `${origin}${path}`,
  })),
});

/** What a page says about itself; `pageHeadFor` adds the rest. */
interface PageFields {
  readonly title: string;
  /** Cut to one line near 160 chars here. */
  readonly description: string;
  readonly ogImagePath: string;
  readonly jsonLd: Readonly<Record<string, unknown>>;
  readonly ogType?: PageHeadInput["ogType"];
  /** Default: the route's own path. */
  readonly canonicalPath?: string;
  readonly breadcrumbJsonLd?: Readonly<Record<string, unknown>>;
}

/** A page's head for `route`: status 200, the route's canonical path and `.md` mirror, a website unless it says otherwise. */
export const pageHeadFor = (route: SiteRoute, origin: string, fields: PageFields): PageHeadInput => {
  const markdownPath = markdownPathFor(route);
  return {
    origin,
    status: 200,
    canonicalPath: fields.canonicalPath ?? sitePathFor(route),
    ogType: fields.ogType ?? "website",
    title: fields.title,
    description: metaDescription(fields.description),
    ogImagePath: fields.ogImagePath,
    jsonLd: fields.jsonLd,
    ...(fields.breadcrumbJsonLd === undefined ? {} : { breadcrumbJsonLd: fields.breadcrumbJsonLd }),
    ...(markdownPath === null ? {} : { markdownAlternatePath: markdownPath }),
  };
};
