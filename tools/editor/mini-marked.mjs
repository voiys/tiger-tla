// Tiny safe Markdown renderer implementing the subset of `marked.Marked` used by
// `@codemirror/lsp-client` (fenced code blocks with walkTokens hook, inline code, bold, paragraphs).
function esc(s) {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderInline(s) {
  let out = "";
  let i = 0;
  while (i < s.length) {
    if (s[i] === "`") {
      const end = s.indexOf("`", i + 1);
      if (end > i) {
        out += `<code>${esc(s.slice(i + 1, end))}</code>`;
        i = end + 1;
        continue;
      }
    }
    if (s[i] === "*" && s[i + 1] === "*") {
      const end = s.indexOf("**", i + 2);
      if (end > i + 1) {
        out += `<strong>${esc(s.slice(i + 2, end))}</strong>`;
        i = end + 2;
        continue;
      }
    }
    out += esc(s[i]);
    i += 1;
  }
  return out;
}

export class Marked {
  constructor(opts = {}) {
    this.walkTokens = opts.walkTokens || null;
  }
  parse(src) {
    const lines = String(src || "").replace(/\r\n/g, "\n").split("\n");
    const html = [];
    let i = 0;
    while (i < lines.length) {
      const fence = lines[i].match(/^```([A-Za-z0-9_+-]*)\s*$/);
      if (fence) {
        const lang = fence[1] || "";
        const codeLines = [];
        i += 1;
        while (i < lines.length && !/^```\s*$/.test(lines[i])) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1;
        const tok = { type: "code", lang, text: codeLines.join("\n") };
        if (this.walkTokens) this.walkTokens(tok);
        if (tok.type === "html" && typeof tok.text === "string") {
          html.push(tok.text);
        } else {
          html.push(`<pre><code>${esc(tok.text)}</code></pre>`);
        }
        continue;
      }
      if (!lines[i].trim()) {
        i += 1;
        continue;
      }
      const para = [];
      while (i < lines.length && lines[i].trim() && !/^```/.test(lines[i])) {
        para.push(renderInline(lines[i]));
        i += 1;
      }
      html.push(`<p>${para.join("<br>")}</p>`);
    }
    return html.join("");
  }
}
