/**
 * Editorial shell chrome: header (brand, Learn, Docs, Playground, ⌘K Search,
 * theme toggle, GitHub), mobile drawer, footer and the shell-rendered 404.
 * Owned by P-01. Views are generic over the caller's Message type so the
 * router can thread its own `h` builder through; nothing here holds state.
 *
 * Also exports DOM-free link tables (`PRIMARY_NAV`, `FOOTER_COLUMNS`,
 * `renderStaticNavHtml`) that Edge code may reuse for no-JS fallbacks.
 */
import type { Html, HtmlBuilder } from "foldkit/html";

import { GITHUB_REPO_URL, type SiteRoute, type ThemeMode } from "./contracts.ts";

export interface NavItem {
  readonly href: string;
  readonly label: string;
  readonly isActive: (route: SiteRoute) => boolean;
}

export const PRIMARY_NAV: ReadonlyArray<NavItem> = [
  {
    href: "/learn",
    label: "Learn",
    isActive: (route) => route._tag === "LearnIndex" || route._tag === "LearnChapter",
  },
  {
    href: "/docs",
    label: "Docs",
    isActive: (route) => route._tag === "DocsIndex" || route._tag === "DocsArticle",
  },
  {
    href: "/playground",
    label: "Playground",
    isActive: (route) => route._tag === "Playground" || route._tag === "SharedPlayground",
  },
];

export interface FooterLink {
  readonly href: string;
  readonly label: string;
  /** External links open in a new tab and are skipped by the client router. */
  readonly external?: boolean;
}

export interface FooterColumn {
  readonly heading: string;
  readonly links: ReadonlyArray<FooterLink>;
}

export const FOOTER_COLUMNS: ReadonlyArray<FooterColumn> = [
  {
    heading: "Site",
    links: [
      { href: "/learn", label: "Learn TLA+" },
      { href: "/docs", label: "Docs" },
      { href: "/playground", label: "Playground" },
      { href: "/docs/reference/cli", label: "CLI reference" },
    ],
  },
  {
    heading: "For agents",
    links: [
      { href: "/skill.md", label: "/skill.md" },
      { href: "/llms.txt", label: "/llms.txt" },
      { href: "/llms-full.txt", label: "/llms-full.txt" },
    ],
  },
  {
    heading: "Project",
    links: [
      { href: GITHUB_REPO_URL, label: "GitHub", external: true },
      { href: `${GITHUB_REPO_URL}/releases`, label: "Releases", external: true },
      { href: `${GITHUB_REPO_URL}/blob/main/BENCHMARKS.md`, label: "Benchmarks", external: true },
      {
        href: "https://github.com/tlaplus/model-checker-hardening/blob/main/generic/ttla.toml",
        label: "FuzzTLA (TLA+ Foundation)",
        external: true,
      },
    ],
  },
];

export const SITE_TAGLINE = "A TLA+ model checker. No JVM.";

export interface HeaderProps<Message> {
  readonly route: SiteRoute;
  readonly theme: ThemeMode;
  readonly isNavOpen: boolean;
  readonly onToggleTheme: Message;
  readonly onOpenSearch: Message;
  readonly onToggleNav: Message;
}

// --- icons (inline SVG, currentColor, 24px grid) -----------------------------

const icon = <Message>(h: HtmlBuilder<Message>, paths: ReadonlyArray<string>): Html =>
  h.svg(
    [
      h.ViewBox("0 0 24 24"),
      h.Fill("none"),
      h.Stroke("currentColor"),
      h.StrokeWidth("1.75"),
      h.StrokeLinecap("round"),
      h.StrokeLinejoin("round"),
      h.AriaHidden(true),
    ],
    paths.map((d) => h.path([h.D(d)], [])),
  );

const SUN_PATHS = [
  "M12 16a4 4 0 1 0 0-8 4 4 0 0 0 0 8Z",
  "M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41",
];
const MOON_PATHS = ["M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11Z"];
const SEARCH_PATHS = ["M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14Z", "m20 20-3.5-3.5"];
const MENU_PATHS = ["M4 7h16M4 12h16M4 17h16"];
const CLOSE_PATHS = ["M6 6l12 12M18 6 6 18"];
const GITHUB_PATHS = [
  "M9 19c-4.3 1.4-4.3-2.5-6-3m12 5v-3.5c0-1 .1-1.4-.5-2 2.8-.3 5.5-1.4 5.5-6a4.6 4.6 0 0 0-1.3-3.2 4.2 4.2 0 0 0-.1-3.2s-1.1-.3-3.5 1.3a12.3 12.3 0 0 0-6.2 0C6.5 2.8 5.4 3.1 5.4 3.1a4.2 4.2 0 0 0-.1 3.2A4.6 4.6 0 0 0 4 9.5c0 4.6 2.7 5.7 5.5 6-.6.6-.6 1.2-.5 2V21",
];

/**
 * 24px brand emblem, distilled from the State-Space Mark: a warm-paper tile,
 * an ink frame, the torn vermilion slash and the black defect square. The
 * linocut artwork smudges at 24px; this stays crisp. Colours are fixed (it is
 * artwork, not chrome) so it reads the same in both themes.
 */
const brandMark = <Message>(h: HtmlBuilder<Message>): Html =>
  h.svg(
    [h.Class("site-brand-mark"), h.ViewBox("0 0 24 24"), h.Width("24"), h.Height("24"), h.AriaHidden(true)],
    [
      h.rect([h.Width("24"), h.Height("24"), h.Fill("#f4ebda")], []),
      h.rect([h.X("3.25"), h.Y("3.25"), h.Width("17.5"), h.Height("17.5"), h.Fill("none"), h.Stroke("#121211"), h.StrokeWidth("2.5")], []),
      h.path([h.D("M0 18.5 24 5v5L0 23.5Z"), h.Fill("#e8320a")], []),
      h.rect([h.X("13.4"), h.Y("9.9"), h.Width("3.2"), h.Height("3.2"), h.Fill("#121211")], []),
    ],
  );

// --- header --------------------------------------------------------------------

export const siteHeaderView = <Message>(h: HtmlBuilder<Message>, props: HeaderProps<Message>): Html => {
  const navLink = (item: NavItem, className: string): Html =>
    h.li(
      [],
      [
        h.a(
          [
            h.Href(item.href),
            h.Class(className),
            ...(item.isActive(props.route) ? [h.AriaCurrent("page")] : []),
          ],
          [item.label],
        ),
      ],
    );

  const nextTheme: ThemeMode = props.theme === "dark" ? "light" : "dark";

  return h.header(
    [h.Class("site-header")],
    [
      h.div(
        [h.Class("site-header-inner")],
        [
          h.a(
            [h.Href("/"), h.Class("site-brand"), h.AriaLabel("tiger-tla home")],
            [brandMark(h), "tiger-tla"],
          ),
          h.nav(
            [h.AriaLabel("Primary"), h.Class("site-nav")],
            [h.ul([h.Class("site-nav-links")], PRIMARY_NAV.map((item) => navLink(item, "site-nav-link")))],
          ),
          h.div(
            [h.Class("site-nav-actions")],
            [
              h.button(
                [
                  h.Type("button"),
                  h.Class("search-trigger"),
                  h.AriaLabel("Search docs, chapters and presets"),
                  h.AriaHasPopup("dialog"),
                  h.OnClick(props.onOpenSearch),
                ],
                [
                  icon(h, SEARCH_PATHS),
                  h.span([h.Class("search-label")], ["Search"]),
                  h.kbd([h.Class("kbd")], ["⌘K"]),
                ],
              ),
              h.button(
                [
                  h.Type("button"),
                  h.Class("icon-btn theme-toggle"),
                  // Toggle pattern: a stable name + aria-pressed (a name that
                  // flips with the state would make screen readers say
                  // "Switch to light theme, pressed").
                  h.AriaLabel("Dark theme"),
                  h.AriaPressed(props.theme === "dark" ? "true" : "false"),
                  h.Title(`Switch to ${nextTheme} theme`),
                  h.OnClick(props.onToggleTheme),
                ],
                [icon(h, props.theme === "dark" ? SUN_PATHS : MOON_PATHS)],
              ),
              h.a(
                [
                  h.Href(GITHUB_REPO_URL),
                  h.Class("icon-btn"),
                  h.AriaLabel("tiger-tla on GitHub"),
                  h.Title("GitHub"),
                  h.Target("_blank"),
                  h.Rel("noopener noreferrer"),
                ],
                [icon(h, GITHUB_PATHS)],
              ),
              h.button(
                [
                  h.Type("button"),
                  h.Class("icon-btn nav-menu-btn"),
                  h.AriaLabel(props.isNavOpen ? "Close menu" : "Open menu"),
                  h.AriaExpanded(props.isNavOpen),
                  h.AriaControls("site-drawer"),
                  h.OnClick(props.onToggleNav),
                ],
                [icon(h, props.isNavOpen ? CLOSE_PATHS : MENU_PATHS)],
              ),
            ],
          ),
        ],
      ),
      h.div(
        [h.Id("site-drawer"), h.Class("site-drawer"), h.DataAttribute("open", props.isNavOpen ? "true" : "false")],
        [
          h.nav(
            [h.AriaLabel("Mobile")],
            [h.ul([h.Class("site-drawer-links")], PRIMARY_NAV.map((item) => navLink(item, "site-drawer-link")))],
          ),
        ],
      ),
    ],
  );
};

// --- footer --------------------------------------------------------------------

const footerLink = <Message>(h: HtmlBuilder<Message>, link: FooterLink): Html =>
  h.li(
    [],
    [
      h.a(
        link.external === true
          ? [h.Href(link.href), h.Target("_blank"), h.Rel("noopener noreferrer")]
          : [h.Href(link.href)],
        [link.label],
      ),
    ],
  );

export const siteFooterView = <Message>(h: HtmlBuilder<Message>): Html =>
  h.footer(
    [h.Class("site-footer")],
    [
      h.div(
        [h.Class("site-footer-inner")],
        [
          h.div(
            [h.Class("site-footer-col")],
            [
              h.a(
                [h.Href("/"), h.Class("site-brand")],
                [brandMark(h), "tiger-tla"],
              ),
              h.p([h.Class("site-footer-tagline")], [SITE_TAGLINE]),
            ],
          ),
          ...FOOTER_COLUMNS.map((column) =>
            h.div(
              [h.Class("site-footer-col")],
              [h.p([h.Class("eyebrow")], [column.heading]), h.ul([], column.links.map((link) => footerLink(h, link)))],
            ),
          ),
        ],
      ),
      h.p([h.Class("site-footer-meta")], ["tiger-tla · MIT"]),
    ],
  );

// --- shell-rendered 404 ------------------------------------------------------------

export const notFoundView = <Message>(h: HtmlBuilder<Message>, path: string): Html =>
  h.section(
    [h.Class("not-found"), h.AriaLabelledBy("not-found-title")],
    [
      h.p([h.Class("eyebrow")], ["404"]),
      h.h1([h.Id("not-found-title")], ["Unreachable state."]),
      h.p([], [`No route leads to ${path}.`]),
      h.div(
        [h.Class("not-found-links")],
        [
          h.a([h.Href("/"), h.Class("btn btn-primary")], ["Home"]),
          h.a([h.Href("/learn"), h.Class("btn btn-ghost")], ["Learn TLA+"]),
          h.a([h.Href("/docs"), h.Class("btn btn-ghost")], ["Docs"]),
          h.a([h.Href("/playground"), h.Class("btn btn-ghost")], ["Playground"]),
        ],
      ),
    ],
  );

// --- DOM-free helpers for Edge fallbacks ------------------------------------------

const escapeAttr = (value: string): string =>
  value.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** `<nav>` with the primary + agent links as plain HTML (for no-JS crawlers). */
export const renderStaticNavHtml = (): string => {
  const links = [
    { href: "/", label: "tiger-tla" },
    ...PRIMARY_NAV.map(({ href, label }) => ({ href, label })),
    { href: "/skill.md", label: "skill.md" },
    { href: "/llms.txt", label: "llms.txt" },
  ];
  const items = links.map((link) => `<li><a href="${escapeAttr(link.href)}">${escapeAttr(link.label)}</a></li>`).join("");
  return `<nav aria-label="Site"><ul>${items}</ul></nav>`;
};
