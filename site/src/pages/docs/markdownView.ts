/**
 * Markdown AST -> Foldkit VDOM. Every string becomes a text node; there is no
 * innerHTML anywhere, so doc content cannot inject markup or script.
 */
import type { Html, HtmlBuilder } from "foldkit/html";

import type { Block, Inline, TableAlign } from "./markdown.ts";

export type CopyState = { readonly key: string; readonly ok: boolean } | null;

export interface MarkdownRenderContext<Message> {
  readonly h: HtmlBuilder<Message>;
  /** Unique prefix for copy-button keys within the page. */
  readonly keyPrefix: string;
  readonly copied: CopyState;
  readonly onCopy: (key: string, text: string) => Message;
}

const isExternal = (href: string): boolean => /^(https?:)?\/\//i.test(href) || /^mailto:/i.test(href);

export const renderInline = <Message>(h: HtmlBuilder<Message>, nodes: ReadonlyArray<Inline>): ReadonlyArray<Html | string> =>
  nodes.map((node): Html | string => {
    switch (node.t) {
      case "text":
        return node.v;
      case "code":
        return h.code([h.Class("md-code")], [node.v]);
      case "strong":
        return h.strong([], [...renderInline(h, node.c)]);
      case "em":
        return h.em([], [...renderInline(h, node.c)]);
      case "del":
        return h.del([], [...renderInline(h, node.c)]);
      case "br":
        return h.br([]);
      case "link":
        return isExternal(node.href)
          ? h.a([h.Href(node.href), h.Target("_blank"), h.Rel("noopener noreferrer"), h.Class("md-link md-link-external")], [...renderInline(h, node.c)])
          : h.a([h.Href(node.href), h.Class("md-link")], [...renderInline(h, node.c)]);
    }
  });

/** Inline nodes for text placed inside an `<a>` (e.g. a card link): links become spans, never nested anchors. */
export const renderInlinePlain = <Message>(h: HtmlBuilder<Message>, nodes: ReadonlyArray<Inline>): ReadonlyArray<Html | string> =>
  nodes.map((node): Html | string => {
    switch (node.t) {
      case "link":
        return h.span([], [...renderInlinePlain(h, node.c)]);
      case "strong":
        return h.strong([], [...renderInlinePlain(h, node.c)]);
      case "em":
        return h.em([], [...renderInlinePlain(h, node.c)]);
      case "del":
        return h.del([], [...renderInlinePlain(h, node.c)]);
      default:
        return renderInline(h, [node])[0] ?? "";
    }
  });

const LANG_LABEL: Readonly<Record<string, string>> = {
  tla: "TLA+",
  tlaplus: "TLA+",
  pluscal: "PlusCal",
  cfg: "cfg",
  sh: "shell",
  bash: "shell",
  shell: "shell",
  console: "shell",
  zsh: "shell",
  powershell: "PowerShell",
  ps1: "PowerShell",
  json: "JSON",
  ndjson: "NDJSON",
  yaml: "YAML",
  yml: "YAML",
  lua: "Lua",
  toml: "TOML",
  ts: "TypeScript",
  js: "JavaScript",
  zig: "Zig",
  text: "text",
  nix: "Nix",
};

export const copyLabel = (copied: CopyState, key: string, idle: string): string => {
  if (copied === null || copied.key !== key) return idle;
  return copied.ok ? "Copied" : "Copy failed";
};

const alignClass = (align: TableAlign | undefined): string => (align === null || align === undefined ? "" : ` md-align-${align}`);

const CALLOUT_CLASS = { note: "callout-note", tip: "callout-tip", pitfall: "callout-pitfall" } as const;

export const renderBlocks = <Message>(ctx: MarkdownRenderContext<Message>, blocks: ReadonlyArray<Block>, path = "b"): ReadonlyArray<Html> => {
  const { h } = ctx;
  return blocks.map((block, index): Html => {
    const here = `${path}.${index}`;
    switch (block.t) {
      case "heading": {
        const level = Math.min(6, Math.max(2, block.level)); // the page owns the single <h1>
        const children = [
          ...renderInline(h, block.c),
          h.a([h.Href(`#${block.id}`), h.Class("md-anchor"), h.AriaLabel(`Link to “${block.text}”`)], ["#"]),
        ];
        const attrs = [h.Id(block.id), h.Class(`md-h md-h${level}`)];
        switch (level) {
          case 2:
            return h.h2(attrs, children);
          case 3:
            return h.h3(attrs, children);
          case 4:
            return h.h4(attrs, children);
          case 5:
            return h.h5(attrs, children);
          default:
            return h.h6(attrs, children);
        }
      }
      case "paragraph":
        return h.p([h.Class("md-p")], [...renderInline(h, block.c)]);
      case "hr":
        return h.hr([h.Class("md-hr")]);
      case "code": {
        const key = `${ctx.keyPrefix}:${here}`;
        const label = copyLabel(ctx.copied, key, "Copy");
        const langLabel = LANG_LABEL[block.lang] ?? (block.lang === "" ? "code" : block.lang);
        return h.figure(
          [h.Class("md-codeblock"), h.DataAttribute("lang", block.lang === "" ? "text" : block.lang)],
          [
            h.div(
              [h.Class("md-codeblock-bar")],
              [
                h.span([h.Class("md-codeblock-lang")], [langLabel]),
                // the visible text is the accessible name, so "Copied" / "Copy failed" is what a screen reader hears
                h.button(
                  [
                    h.Type("button"),
                    h.Class(`md-copy${label === "Copied" ? " is-copied" : label === "Copy failed" ? " is-failed" : ""}`),
                    h.OnClick(ctx.onCopy(key, block.text)),
                  ],
                  [label, label === "Copy" ? h.span([h.Class("sr-only")], [` ${langLabel} code`]) : h.empty],
                ),
              ],
            ),
            h.pre([h.Class("md-pre"), h.Tabindex(0)], [h.code([], [block.text])]),
          ],
        );
      }
      case "list": {
        const items = block.items.map((item, itemIndex) => {
          const only = item[0];
          // tight list with a single paragraph: render inline, no <p> margins
          if (block.tight && item.length >= 1 && only !== undefined && only.t === "paragraph") {
            return h.li([], [...renderInline(h, only.c), ...renderBlocks(ctx, item.slice(1), `${here}.${itemIndex}`)]);
          }
          return h.li([], [...renderBlocks(ctx, item, `${here}.${itemIndex}`)]);
        });
        return block.ordered
          ? h.ol([h.Class("md-list md-ol"), ...(block.start === 1 ? [] : [h.Start(block.start)])], items)
          : h.ul([h.Class("md-list md-ul")], items);
      }
      case "quote":
        return h.blockquote([h.Class("md-quote")], [...renderBlocks(ctx, block.c, here)]);
      case "callout":
        return h.aside(
          [h.Class(`callout ${CALLOUT_CLASS[block.kind]} md-callout`), h.Role("note")],
          [h.p([h.Class("md-callout-label eyebrow")], [block.label]), ...renderBlocks(ctx, block.c, here)],
        );
      case "table":
        return h.div(
          [h.Class("md-table-wrap"), h.Tabindex(0), h.Role("region"), h.AriaLabel("Table (scrolls horizontally)")],
          [
            h.table(
              [h.Class("md-table")],
              [
                h.thead(
                  [],
                  [h.tr([], block.head.map((cell, col) => h.th([h.Scope("col"), h.Class(`md-th${alignClass(block.align[col])}`)], [...renderInline(h, cell)])))],
                ),
                h.tbody(
                  [],
                  block.rows.map((row) =>
                    h.tr([], row.map((cell, col) => h.td([h.Class(`md-td${alignClass(block.align[col])}`)], [...renderInline(h, cell)]))),
                  ),
                ),
              ],
            ),
          ],
        );
    }
  });
};
