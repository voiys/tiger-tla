/**
 * Small, safe Markdown -> AST parser for the docs article view.
 *
 * Pure and DOM-free (unit tested with `bun test`). It never produces HTML
 * strings: the view turns the AST into Foldkit VDOM text nodes, so doc bodies
 * cannot inject markup. Raw HTML in the source is kept as literal text.
 *
 * Supported: ATX headings, paragraphs, fenced (``` / ~~~) and indented code,
 * GFM tables (with alignment), blockquotes, GFM alerts (`> [!NOTE]`) and
 * `> **Tip:**` callouts, ordered / unordered / nested lists, thematic breaks,
 * YAML frontmatter stripping. Inline: code spans, strong, em, strikethrough,
 * links, autolinks, images (rendered as links), hard breaks, escapes.
 */

// ============================================================================
// AST
// ============================================================================

export type Inline =
  | { readonly t: "text"; readonly v: string }
  | { readonly t: "code"; readonly v: string }
  | { readonly t: "strong"; readonly c: ReadonlyArray<Inline> }
  | { readonly t: "em"; readonly c: ReadonlyArray<Inline> }
  | { readonly t: "del"; readonly c: ReadonlyArray<Inline> }
  | { readonly t: "link"; readonly href: string; readonly c: ReadonlyArray<Inline> }
  | { readonly t: "br" };

export type CalloutKind = "note" | "tip" | "pitfall";
export type TableAlign = "left" | "center" | "right" | null;

export type Block =
  | { readonly t: "heading"; readonly level: 1 | 2 | 3 | 4 | 5 | 6; readonly id: string; readonly c: ReadonlyArray<Inline>; readonly text: string }
  | { readonly t: "paragraph"; readonly c: ReadonlyArray<Inline> }
  | { readonly t: "code"; readonly lang: string; readonly text: string }
  | { readonly t: "list"; readonly ordered: boolean; readonly start: number; readonly tight: boolean; readonly items: ReadonlyArray<ReadonlyArray<Block>> }
  | { readonly t: "quote"; readonly c: ReadonlyArray<Block> }
  | { readonly t: "callout"; readonly kind: CalloutKind; readonly label: string; readonly c: ReadonlyArray<Block> }
  | {
      readonly t: "table";
      readonly align: ReadonlyArray<TableAlign>;
      readonly head: ReadonlyArray<ReadonlyArray<Inline>>;
      readonly rows: ReadonlyArray<ReadonlyArray<ReadonlyArray<Inline>>>;
    }
  | { readonly t: "hr" };

export interface HeadingRef {
  readonly level: number;
  readonly id: string;
  readonly text: string;
}

// ============================================================================
// Helpers
// ============================================================================

/** `---\nkey: value\n---\n` at the very top. */
export const stripFrontmatter = (source: string): string => {
  const normalized = source.replace(/\r\n?/g, "\n");
  if (!normalized.startsWith("---\n")) return normalized;
  const end = normalized.indexOf("\n---", 4);
  if (end === -1) return normalized;
  const after = normalized.indexOf("\n", end + 4);
  return after === -1 ? "" : normalized.slice(after + 1);
};

/** GitHub-style heading slug: lowercase, punctuation dropped, spaces -> dashes. */
export const slugify = (text: string): string => {
  const slug = text
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^\p{L}\p{N}\s_-]/gu, "")
    .trim()
    .replace(/\s+/g, "-")
    .replace(/-{2,}/g, "-");
  return slug === "" ? "section" : slug;
};

/** Hands out unique ids (`x`, `x-1`, `x-2`, ...) across one rendered document. */
export class SlugRegistry {
  private readonly seen = new Map<string, number>();

  constructor(reserved: Iterable<string> = []) {
    for (const id of reserved) this.seen.set(id, 0);
  }

  next(text: string): string {
    const base = slugify(text);
    const count = this.seen.get(base);
    if (count === undefined) {
      this.seen.set(base, 0);
      return base;
    }
    let n = count + 1;
    while (this.seen.has(`${base}-${n}`)) n += 1;
    this.seen.set(base, n);
    this.seen.set(`${base}-${n}`, 0);
    return `${base}-${n}`;
  }
}

/**
 * Only http(s), mailto, same-site absolute/relative paths and fragments.
 * Control characters, tabs, newlines and other whitespace are rejected outright:
 * the URL parser strips tab/LF/CR, so `java\tscript:` would otherwise slip past
 * the scheme check as a "relative path" and come back as `javascript:`.
 */
const UNSAFE_HREF_CHAR = /[\u0000-\u0020\u007f-\u009f\u00a0\u1680\u2000-\u200f\u2028\u2029\u202f\u205f\u3000\ufeff\\]/;
export const safeHref = (raw: string): string | null => {
  const href = raw.trim();
  if (href === "") return null;
  if (UNSAFE_HREF_CHAR.test(href)) return null;
  if (href.startsWith("#") || href.startsWith("/") || href.startsWith("./") || href.startsWith("../")) {
    return href.startsWith("//") ? null : href;
  }
  const scheme = /^([a-z][a-z0-9+.-]*):/i.exec(href);
  if (scheme === null) return href; // relative path like `cli.md`
  const name = (scheme[1] ?? "").toLowerCase();
  return name === "http" || name === "https" || name === "mailto" ? href : null;
};

export const inlineText = (nodes: ReadonlyArray<Inline>): string =>
  nodes
    .map((node) => {
      switch (node.t) {
        case "text":
        case "code":
          return node.v;
        case "br":
          return " ";
        default:
          return inlineText(node.c);
      }
    })
    .join("");

// ============================================================================
// Inline parsing
// ============================================================================

const ESCAPABLE = new Set("\\`*_{}[]()#+-.!|~<>\"'");

const findClosingBracket = (text: string, open: number): number => {
  let depth = 0;
  for (let i = open; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === "\\") {
      i += 1;
      continue;
    }
    if (ch === "`") {
      // skip code span
      let run = 1;
      while (text[i + run] === "`") run += 1;
      const close = text.indexOf("`".repeat(run), i + run);
      if (close !== -1) i = close + run - 1;
      continue;
    }
    if (ch === "[") depth += 1;
    else if (ch === "]") {
      depth -= 1;
      if (depth === 0) return i;
    }
  }
  return -1;
};

/** `(url "title")` right after `]`. Returns [href, endIndexExclusive]. */
const readLinkTarget = (text: string, start: number): readonly [string, number] | null => {
  if (text[start] !== "(") return null;
  let depth = 0;
  for (let i = start; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === "\\") {
      i += 1;
      continue;
    }
    if (ch === "(") depth += 1;
    else if (ch === ")") {
      depth -= 1;
      if (depth === 0) {
        const inner = text.slice(start + 1, i).trim();
        const urlPart = inner.startsWith("<") ? inner.slice(1, inner.indexOf(">") === -1 ? undefined : inner.indexOf(">")) : inner.split(/\s+/)[0] ?? "";
        return [urlPart, i + 1];
      }
    } else if (ch === "\n" && depth === 1 && text[i + 1] === "\n") return null;
  }
  return null;
};

const isWordChar = (ch: string | undefined): boolean => ch !== undefined && /[\p{L}\p{N}]/u.test(ch);

/** Finds the closing delimiter run for emphasis, skipping code spans and escapes. */
const findEmphasisClose = (text: string, from: number, delim: string): number => {
  for (let i = from; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === "\\") {
      i += 1;
      continue;
    }
    if (ch === "`") {
      let run = 1;
      while (text[i + run] === "`") run += 1;
      const close = text.indexOf("`".repeat(run), i + run);
      if (close !== -1) {
        i = close + run - 1;
        continue;
      }
    }
    if (text.startsWith(delim, i)) {
      const before = text[i - 1];
      if (before === undefined || /\s/.test(before)) continue; // closer must not follow whitespace
      if (delim.length === 1 && text[i + 1] === delim[0]) {
        // `**` inside `*...*`: skip the pair
        i += 1;
        continue;
      }
      if (delim[0] === "_" && isWordChar(text[i + delim.length])) continue; // intraword underscore
      return i;
    }
  }
  return -1;
};

export const parseInline = (source: string): ReadonlyArray<Inline> => {
  const out: Inline[] = [];
  let buffer = "";
  const flush = (): void => {
    if (buffer !== "") {
      const last = out[out.length - 1];
      if (last !== undefined && last.t === "text") out[out.length - 1] = { t: "text", v: last.v + buffer };
      else out.push({ t: "text", v: buffer });
      buffer = "";
    }
  };
  const push = (node: Inline): void => {
    flush();
    out.push(node);
  };

  const text = source;
  let i = 0;
  while (i < text.length) {
    const ch = text[i] ?? "";

    // escapes + backslash hard break
    if (ch === "\\") {
      const next = text[i + 1];
      if (next === "\n") {
        push({ t: "br" });
        i += 2;
        continue;
      }
      if (next !== undefined && ESCAPABLE.has(next)) {
        buffer += next;
        i += 2;
        continue;
      }
      buffer += ch;
      i += 1;
      continue;
    }

    // hard break: two+ spaces before newline
    if (ch === "\n") {
      if (/ {2,}$/.test(buffer)) {
        buffer = buffer.replace(/ +$/, "");
        push({ t: "br" });
      } else {
        buffer = buffer.replace(/ +$/, "");
        buffer += " ";
      }
      i += 1;
      while (text[i] === " ") i += 1;
      continue;
    }

    // code span
    if (ch === "`") {
      let run = 1;
      while (text[i + run] === "`") run += 1;
      const fence = "`".repeat(run);
      const close = text.indexOf(fence, i + run);
      if (close !== -1 && text[close + run] !== "`") {
        let code = text.slice(i + run, close).replace(/\n/g, " ");
        if (code.length > 2 && code.startsWith(" ") && code.endsWith(" ") && code.trim() !== "") code = code.slice(1, -1);
        push({ t: "code", v: code });
        i = close + run;
        continue;
      }
      buffer += fence;
      i += run;
      continue;
    }

    // autolink <https://...>
    if (ch === "<") {
      const close = text.indexOf(">", i + 1);
      if (close !== -1) {
        const inner = text.slice(i + 1, close);
        if (/^(https?:\/\/|mailto:)[^\s<>]+$/i.test(inner)) {
          const href = safeHref(inner);
          if (href !== null) {
            push({ t: "link", href, c: [{ t: "text", v: inner.replace(/^mailto:/i, "") }] });
            i = close + 1;
            continue;
          }
        }
      }
      buffer += ch;
      i += 1;
      continue;
    }

    // links and images
    if (ch === "[" || (ch === "!" && text[i + 1] === "[")) {
      const isImage = ch === "!";
      const open = isImage ? i + 1 : i;
      const close = findClosingBracket(text, open);
      if (close !== -1) {
        const target = readLinkTarget(text, close + 1);
        if (target !== null) {
          const [rawHref, end] = target;
          const label = parseInline(text.slice(open + 1, close));
          const href = safeHref(rawHref);
          if (href === null) {
            for (const node of label) push(node);
          } else if (isImage) {
            const alt = inlineText(label);
            push({ t: "link", href, c: [{ t: "text", v: alt === "" ? "image" : alt }] });
          } else {
            push({ t: "link", href, c: label });
          }
          i = end;
          continue;
        }
      }
      buffer += ch;
      i += 1;
      continue;
    }

    // strikethrough
    if (ch === "~" && text[i + 1] === "~") {
      const close = findEmphasisClose(text, i + 2, "~~");
      if (close !== -1 && !/\s/.test(text[i + 2] ?? " ")) {
        push({ t: "del", c: parseInline(text.slice(i + 2, close)) });
        i = close + 2;
        continue;
      }
    }

    // strong / em
    if (ch === "*" || ch === "_") {
      const double = text[i + 1] === ch;
      const delim = double ? ch + ch : ch;
      const after = text[i + delim.length];
      const before = text[i - 1];
      const canOpen =
        after !== undefined && !/\s/.test(after) && !(ch === "_" && isWordChar(before));
      if (canOpen) {
        const close = findEmphasisClose(text, i + delim.length, delim);
        if (close !== -1 && close > i + delim.length) {
          const inner = parseInline(text.slice(i + delim.length, close));
          push(double ? { t: "strong", c: inner } : { t: "em", c: inner });
          i = close + delim.length;
          continue;
        }
      }
      buffer += delim;
      i += delim.length;
      continue;
    }

    buffer += ch;
    i += 1;
  }
  flush();
  // trim a trailing soft-break space
  const last = out[out.length - 1];
  if (last !== undefined && last.t === "text" && last.v.endsWith(" ")) {
    const trimmed = last.v.replace(/\s+$/, "");
    if (trimmed === "") out.pop();
    else out[out.length - 1] = { t: "text", v: trimmed };
  }
  return out;
};

// ============================================================================
// Block parsing
// ============================================================================

const FENCE = /^ {0,3}(`{3,}|~{3,})\s*([^`\s]*)[^`]*$/;
const HEADING = /^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$/;
const HR = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
const BULLET = /^( {0,3})([-*+])([ \t]+)(.*)$/;
const ORDERED = /^( {0,3})(\d{1,9})([.)])([ \t]+)(.*)$/;
const TABLE_DELIM = /^ {0,3}\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$/;

const isBlank = (line: string): boolean => line.trim() === "";

/** Splits a table row on `|`, honouring `\|` escapes and code spans. */
export const splitTableRow = (line: string): string[] => {
  let row = line.trim();
  if (row.startsWith("|")) row = row.slice(1);
  if (row.endsWith("|") && !row.endsWith("\\|")) row = row.slice(0, -1);
  const cells: string[] = [];
  let cell = "";
  let inCode = 0;
  for (let i = 0; i < row.length; i += 1) {
    const ch = row[i] ?? "";
    if (ch === "\\" && row[i + 1] === "|") {
      cell += "|";
      i += 1;
      continue;
    }
    if (ch === "`") {
      let run = 1;
      while (row[i + run] === "`") run += 1;
      if (inCode === 0) {
        if (row.indexOf("`".repeat(run), i + run) !== -1) inCode = run;
      } else if (inCode === run) inCode = 0;
      cell += "`".repeat(run);
      i += run - 1;
      continue;
    }
    if (ch === "|" && inCode === 0) {
      cells.push(cell.trim());
      cell = "";
      continue;
    }
    cell += ch;
  }
  cells.push(cell.trim());
  return cells;
};

const parseAlign = (cell: string): TableAlign => {
  const c = cell.trim();
  const left = c.startsWith(":");
  const right = c.endsWith(":");
  if (left && right) return "center";
  if (right) return "right";
  if (left) return "left";
  return null;
};

const CALLOUT_ALERT = /^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION|PITFALL)\]\s*(.*)$/i;
const CALLOUT_LEAD = /^\*\*(Note|Tip|Pitfall|Warning|Caution|Important|Heads up)[:.]?\*\*[:.]?\s*/i;

const calloutKindOf = (word: string): CalloutKind => {
  const w = word.toLowerCase();
  if (w === "tip") return "tip";
  if (w === "warning" || w === "caution" || w === "pitfall") return "pitfall";
  return "note";
};

const calloutLabelOf = (word: string): string => {
  const w = word.toLowerCase();
  if (w === "heads up") return "Heads up";
  return w.charAt(0).toUpperCase() + w.slice(1);
};

/** Removes up to `n` columns of leading indentation (tabs count as 4). */
const dedent = (line: string, n: number): string => {
  let col = 0;
  let i = 0;
  while (i < line.length && col < n) {
    const ch = line[i];
    if (ch === " ") col += 1;
    else if (ch === "\t") col += 4;
    else break;
    i += 1;
  }
  return line.slice(i);
};

const indentOf = (line: string): number => {
  let col = 0;
  for (const ch of line) {
    if (ch === " ") col += 1;
    else if (ch === "\t") col += 4;
    else break;
  }
  return col;
};

interface ParseState {
  readonly slugs: SlugRegistry;
}

const startsBlock = (line: string): boolean =>
  FENCE.test(line) ||
  HEADING.test(line) ||
  HR.test(line) ||
  /^ {0,3}>/.test(line) ||
  BULLET.test(line) ||
  ORDERED.test(line);

const parseBlocks = (lines: ReadonlyArray<string>, state: ParseState): Block[] => {
  const blocks: Block[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i] ?? "";
    if (isBlank(line)) {
      i += 1;
      continue;
    }

    // fenced code
    const fence = FENCE.exec(line);
    if (fence !== null) {
      const marker = fence[1] ?? "```";
      const lang = (fence[2] ?? "").toLowerCase();
      const indent = indentOf(line);
      const body: string[] = [];
      i += 1;
      while (i < lines.length) {
        const current = lines[i] ?? "";
        const closer = new RegExp(`^ {0,3}${marker[0] === "`" ? "`" : "~"}{${marker.length},}\\s*$`);
        if (closer.test(current)) {
          i += 1;
          break;
        }
        body.push(dedent(current, indent));
        i += 1;
      }
      blocks.push({ t: "code", lang, text: body.join("\n") });
      continue;
    }

    // indented code (4+ spaces), never continues a paragraph
    if (indentOf(line) >= 4) {
      const body: string[] = [];
      while (i < lines.length) {
        const current = lines[i] ?? "";
        if (isBlank(current)) {
          body.push("");
          i += 1;
          continue;
        }
        if (indentOf(current) < 4) break;
        body.push(dedent(current, 4));
        i += 1;
      }
      while (body.length > 0 && body[body.length - 1] === "") body.pop();
      blocks.push({ t: "code", lang: "", text: body.join("\n") });
      continue;
    }

    // heading
    const heading = HEADING.exec(line);
    if (heading !== null) {
      const level = (heading[1] ?? "#").length as 1 | 2 | 3 | 4 | 5 | 6;
      const raw = (heading[2] ?? "").trim();
      const c = parseInline(raw);
      const text = inlineText(c);
      blocks.push({ t: "heading", level, id: state.slugs.next(text), c, text });
      i += 1;
      continue;
    }

    // thematic break
    if (HR.test(line)) {
      blocks.push({ t: "hr" });
      i += 1;
      continue;
    }

    // blockquote / callout
    if (/^ {0,3}>/.test(line)) {
      const inner: string[] = [];
      while (i < lines.length) {
        const current = lines[i] ?? "";
        if (/^ {0,3}>/.test(current)) {
          inner.push(current.replace(/^ {0,3}> ?/, ""));
          i += 1;
        } else if (!isBlank(current) && inner.length > 0 && !isBlank(inner[inner.length - 1] ?? "") && !startsBlock(current)) {
          inner.push(current); // lazy continuation
          i += 1;
        } else break;
      }
      const first = inner[0] ?? "";
      const alert = CALLOUT_ALERT.exec(first.trim());
      if (alert !== null) {
        const word = alert[1] ?? "note";
        const rest = [alert[2] ?? "", ...inner.slice(1)];
        blocks.push({ t: "callout", kind: calloutKindOf(word), label: calloutLabelOf(word), c: parseBlocks(rest, state) });
        continue;
      }
      const lead = CALLOUT_LEAD.exec(first.trim());
      if (lead !== null) {
        const word = lead[1] ?? "note";
        const rest = [first.trim().slice(lead[0].length), ...inner.slice(1)];
        blocks.push({ t: "callout", kind: calloutKindOf(word), label: calloutLabelOf(word), c: parseBlocks(rest, state) });
        continue;
      }
      blocks.push({ t: "quote", c: parseBlocks(inner, state) });
      continue;
    }

    // lists
    const bullet = BULLET.exec(line);
    const ordered = bullet === null ? ORDERED.exec(line) : null;
    if (bullet !== null || ordered !== null) {
      const isOrdered = ordered !== null;
      const marker = isOrdered ? (ordered?.[3] ?? ".") : (bullet?.[2] ?? "-");
      const start = isOrdered ? Number.parseInt(ordered?.[2] ?? "1", 10) : 1;
      const items: Block[][] = [];
      let tight = true;
      let sawBlankBetween = false;
      while (i < lines.length) {
        const current = lines[i] ?? "";
        const b = BULLET.exec(current);
        const o = ORDERED.exec(current);
        const match = isOrdered ? (o !== null && o[3] === marker ? o : null) : b !== null && b[2] === marker ? b : null;
        if (match === null) break;
        if (sawBlankBetween) tight = false;
        const markerWidth = isOrdered
          ? (o?.[1] ?? "").length + (o?.[2] ?? "").length + 1 + Math.min((o?.[4] ?? " ").length, 4)
          : (b?.[1] ?? "").length + 1 + Math.min((b?.[3] ?? " ").length, 4);
        const firstContent = isOrdered ? (o?.[5] ?? "") : (b?.[4] ?? "");
        const itemLines: string[] = [firstContent];
        i += 1;
        let blankRun = 0;
        while (i < lines.length) {
          const next = lines[i] ?? "";
          if (isBlank(next)) {
            blankRun += 1;
            itemLines.push("");
            i += 1;
            continue;
          }
          if (indentOf(next) >= markerWidth) {
            if (blankRun > 0) tight = false;
            blankRun = 0;
            itemLines.push(dedent(next, markerWidth));
            i += 1;
            continue;
          }
          if (blankRun === 0 && !startsBlock(next) && !isBlank(itemLines[itemLines.length - 1] ?? "")) {
            itemLines.push(next.trimStart()); // lazy paragraph continuation
            i += 1;
            continue;
          }
          break;
        }
        while (itemLines.length > 0 && isBlank(itemLines[itemLines.length - 1] ?? "")) itemLines.pop();
        sawBlankBetween = blankRun > 0;
        items.push(parseBlocks(itemLines, state));
      }
      blocks.push({ t: "list", ordered: isOrdered, start, tight, items });
      continue;
    }

    // table: header row + delimiter row
    const delimLine = lines[i + 1];
    if (line.includes("|") && delimLine !== undefined && TABLE_DELIM.test(delimLine) && delimLine.includes("-")) {
      const head = splitTableRow(line);
      const align = splitTableRow(delimLine).map(parseAlign);
      if (align.length === head.length) {
        i += 2;
        const rows: Array<ReadonlyArray<ReadonlyArray<Inline>>> = [];
        while (i < lines.length) {
          const current = lines[i] ?? "";
          if (isBlank(current) || !current.includes("|") || startsBlock(current)) break;
          const cells = splitTableRow(current);
          const normalized = head.map((_, col) => parseInline(cells[col] ?? ""));
          rows.push(normalized);
          i += 1;
        }
        blocks.push({ t: "table", align, head: head.map((cell) => parseInline(cell)), rows });
        continue;
      }
    }

    // paragraph
    const para: string[] = [line.trimStart()];
    i += 1;
    while (i < lines.length) {
      const current = lines[i] ?? "";
      if (isBlank(current) || startsBlock(current)) break;
      const nextLine = lines[i + 1];
      if (current.includes("|") && nextLine !== undefined && TABLE_DELIM.test(nextLine) && nextLine.includes("-")) break;
      para.push(current.trimStart());
      i += 1;
    }
    blocks.push({ t: "paragraph", c: parseInline(para.join("\n")) });
  }
  return blocks;
};

export interface ParseOptions {
  /** Ids already used on the page (section anchors), so headings never collide. */
  readonly reservedIds?: Iterable<string>;
  /** Shared registry when several bodies render into one page. */
  readonly slugs?: SlugRegistry;
}

export const parseMarkdown = (source: string, options: ParseOptions = {}): ReadonlyArray<Block> => {
  const slugs = options.slugs ?? new SlugRegistry(options.reservedIds ?? []);
  const lines = stripFrontmatter(source).replace(/\t/g, "    ").split("\n");
  return parseBlocks(lines, { slugs });
};

/** Headings in document order (for the on-page TOC). */
export const collectHeadings = (blocks: ReadonlyArray<Block>, maxLevel = 3): HeadingRef[] => {
  const out: HeadingRef[] = [];
  for (const block of blocks) {
    if (block.t === "heading" && block.level <= maxLevel) out.push({ level: block.level, id: block.id, text: block.text });
  }
  return out;
};

/** True when the body contains a fenced TLA+/PlusCal/cfg block. */
export const hasTlaCode = (blocks: ReadonlyArray<Block>): boolean =>
  blocks.some((block) => {
    if (block.t === "code") return block.lang === "tla" || block.lang === "tlaplus" || block.lang === "pluscal";
    if (block.t === "list") return block.items.some(hasTlaCode);
    if (block.t === "quote" || block.t === "callout") return hasTlaCode(block.c);
    return false;
  });

/** Plain-text word count of Markdown (frontmatter and syntax stripped roughly). */
export const countWords = (source: string): number => {
  const text = stripFrontmatter(source)
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/[#>*_`|[\]()~-]/g, " ");
  const words = text.match(/[\p{L}\p{N}][\p{L}\p{N}'’.]*/gu);
  return words === null ? 0 : words.length;
};
