import { EditorState, StateEffect, StateField, RangeSetBuilder } from "@codemirror/state";
import {
  EditorView,
  Decoration,
  WidgetType,
  ViewPlugin,
  keymap,
  lineNumbers,
  highlightActiveLine,
  highlightActiveLineGutter,
  drawSelection,
} from "@codemirror/view";
import {
  StreamLanguage,
  HighlightStyle,
  syntaxHighlighting,
  bracketMatching,
} from "@codemirror/language";
import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import { autocompletion, completionKeymap } from "@codemirror/autocomplete";
import { setDiagnostics, lintGutter, linter } from "@codemirror/lint";
import {
  LSPClient,
  LSPPlugin,
  Workspace,
  serverCompletion,
  hoverTooltips,
  signatureHelp,
  jumpToDefinition,
  jumpToDefinitionKeymap,
  findReferencesKeymap,
  serverDiagnostics,
} from "@codemirror/lsp-client";
import { tags } from "@lezer/highlight";

// ---- Frame-0 Lexical Highlighting (TLA+, PlusCal, and .cfg) ----

const TLA_KEYWORDS = new Set([
  "MODULE", "EXTENDS", "INSTANCE", "WITH", "LOCAL", "RECURSIVE",
  "VARIABLES", "VARIABLE", "CONSTANTS", "CONSTANT", "ASSUME", "ASSUMPTION",
  "AXIOM", "THEOREM", "PROPOSITION", "LEMMA", "COROLLARY", "LET", "IN",
  "IF", "THEN", "ELSE", "CASE", "OTHER", "CHOOSE", "DOMAIN", "SUBSET",
  "UNION", "ENABLED", "UNCHANGED", "LAMBDA", "EXCEPT", "BY", "OBVIOUS",
  "OMITTED", "PROOF", "QED", "HAVE", "TAKE", "WITNESS", "PICK", "SUFFICES",
  "PROVE", "DEFINE", "DEF", "DEFS", "USE", "HIDE", "ONLY", "NEW", "STATE",
  "ACTION", "TEMPORAL", "BOOLEAN", "STRING",
]);

const PCAL_KEYWORDS = new Set([
  "algorithm", "fair", "variables", "variable", "define", "macro",
  "procedure", "process", "begin", "end", "if", "then", "else", "elsif",
  "either", "or", "while", "with", "do", "await", "when", "skip", "call",
  "return", "goto", "print", "assert", "self", "pc", "stack", "Done",
  "BOOLEAN", "STRING", "DOMAIN", "SUBSET", "UNION", "CHOOSE", "IF",
  "THEN", "ELSE", "LET", "IN", "CASE", "OTHER", "EXCEPT", "UNCHANGED",
  "ENABLED", "LAMBDA",
]);

const CFG_KEYWORDS = new Set([
  "CONSTANT", "CONSTANTS", "INVARIANT", "INVARIANTS", "PROPERTY", "PROPERTIES",
  "CONSTRAINT", "CONSTRAINTS", "ACTION_CONSTRAINT", "ACTION_CONSTRAINTS",
  "SPECIFICATION", "INIT", "NEXT", "SYMMETRY", "VIEW", "ALIAS",
  "POSTCONDITION", "POSTCONDITIONS", "_POSSIBLE", "_RL_REWARD", "CHECK_DEADLOCK",
]);

function scanTlaStream(stream, state) {
  if (state.inPcal) {
    if (stream.match("*)")) {
      state.inPcal = false;
      state.commentDepth = 0;
      return "comment";
    }
    if (stream.eatSpace()) return null;
    if (stream.match("\\*")) {
      stream.skipToEnd();
      return "comment";
    }
    if (stream.match("(*")) {
      state.pcalCommentDepth += 1;
      return "comment";
    }
    if (state.pcalCommentDepth > 0) {
      while (!stream.eol()) {
        if (stream.match("(*")) state.pcalCommentDepth += 1;
        else if (stream.match("*)")) {
          state.pcalCommentDepth -= 1;
          if (state.pcalCommentDepth === 0) break;
        } else stream.next();
      }
      return "comment";
    }
    if (stream.match(/^--(?:algorithm|fair)\b/)) return "keyword";
    if (stream.match(/^"(?:[^"\\]|\\.)*"?/)) return "string";
    if (stream.match(/^[0-9]+/)) return "number";
    if (stream.match(/^\\[A-Za-z]+/)) return "operator";
    if (stream.match(/^[A-Za-z_][A-Za-z0-9_]*/)) {
      const w = stream.current();
      if (w === "TRUE" || w === "FALSE") return "bool";
      if (PCAL_KEYWORDS.has(w)) return "keyword";
      if (/^\s*:(?![=:])/.test(stream.string.slice(stream.pos))) return "labelName";
      return "variableName";
    }
    if (stream.match(/^(?:\/\\|\\\/|:=|==|=>|<=>|~>|\|->|->|<-|\/=|<=|>=|<<|>>|\[\]|<>|\|\||::|[+\-*/%=<>~#.@:,;()[\]{}|!])/)) {
      return "operator";
    }
    stream.next();
    return null;
  }

  if (state.commentDepth > 0) {
    if (state.commentDepth === 1 && stream.match(/^\s*--(?:fair\s+)?algorithm\b/)) {
      state.inPcal = true;
      return "keyword";
    }
    while (!stream.eol()) {
      if (state.commentDepth === 1 && stream.match(/^--(?:fair\s+)?algorithm\b/, false)) {
        return "comment";
      }
      if (stream.match("(*")) state.commentDepth += 1;
      else if (stream.match("*)")) {
        state.commentDepth -= 1;
        if (state.commentDepth === 0) break;
      } else {
        stream.next();
      }
    }
    return "comment";
  }

  if (stream.eatSpace()) return null;
  if (stream.match("\\*")) {
    stream.skipToEnd();
    return "comment";
  }
  if (stream.match("(*")) {
    const rest = stream.string.slice(stream.pos);
    if (/^\s*--(?:fair\s+)?algorithm\b/.test(rest)) {
      state.commentDepth = 1;
      state.inPcal = true;
      return "comment";
    }
    state.commentDepth = 1;
    while (!stream.eol() && state.commentDepth > 0) {
      if (stream.match("(*")) state.commentDepth += 1;
      else if (stream.match("*)")) state.commentDepth -= 1;
      else stream.next();
    }
    return "comment";
  }
  if (stream.match(/^-{4,}/) || stream.match(/^={4,}/)) return "meta";
  if (stream.match(/^"(?:[^"\\]|\\.)*"?/)) return "string";
  if (stream.match(/^\\[bB][01]+/) || stream.match(/^\\[oO][0-7]+/) || stream.match(/^\\[hH][0-9a-fA-F]+/)) {
    return "number";
  }
  if (stream.match(/^[0-9]+/)) return "number";
  if (stream.match(/^(?:WF_|SF_)/)) return "keyword";
  if (stream.match(/^\\[A-Za-z]+/)) return "operator";
  if (stream.match(/^[A-Za-z_][A-Za-z0-9_]*'/)) return "variableName.special";
  if (stream.match(/^[A-Za-z_][A-Za-z0-9_]*/)) {
    const w = stream.current();
    if (w === "TRUE" || w === "FALSE") return "bool";
    if (TLA_KEYWORDS.has(w)) return "keyword";
    if (/^\s*(?:\([^)]*\))?\s*==/.test(stream.string.slice(stream.pos))) return "variableName.definition";
    return "variableName";
  }
  if (stream.match(/^(?:\/\\|\\\/|<=>|-\+->|\|->|>>_|\]_|=>|~>|->|<-|==|=<|<=|>=|\/=|\.\.|:=|::|:>|<:|@@|<<|>>|\[\]|<>|[∧∨¬∈∉⇒≡⇔≠≤≥∪∩⊆×∀∃□◇↦→←≜⟨⟩∘÷⊂⊃⊇↝‥⋅+\-*/%=<>~#'!@.,:;()[\]{}|\\])/)) {
    return "operator";
  }
  stream.next();
  return null;
}

const tlaLanguage = StreamLanguage.define({
  name: "tlaplus",
  startState: () => ({ commentDepth: 0, inPcal: false, pcalCommentDepth: 0 }),
  token: scanTlaStream,
  languageData: { commentTokens: { line: "\\*", block: { open: "(*", close: "*)" } } },
});

const cfgLanguage = StreamLanguage.define({
  name: "tlaplus-cfg",
  startState: () => ({ commentDepth: 0 }),
  token(stream, state) {
    if (state.commentDepth > 0) {
      while (!stream.eol() && state.commentDepth > 0) {
        if (stream.match("(*")) state.commentDepth += 1;
        else if (stream.match("*)")) state.commentDepth -= 1;
        else stream.next();
      }
      return "comment";
    }
    if (stream.eatSpace()) return null;
    if (stream.match("\\*")) {
      stream.skipToEnd();
      return "comment";
    }
    if (stream.match("(*")) {
      state.commentDepth = 1;
      return "comment";
    }
    if (stream.match(/^"(?:[^"\\]|\\.)*"?/)) return "string";
    if (stream.match(/^[0-9]+/)) return "number";
    if (stream.match(/^[A-Za-z_][A-Za-z0-9_]*/)) {
      const w = stream.current();
      if (w === "TRUE" || w === "FALSE") return "bool";
      if (CFG_KEYWORDS.has(w)) return "keyword";
      return "variableName";
    }
    if (stream.match(/^(?:<-|=|[{}(),!])/)) return "operator";
    stream.next();
    return null;
  },
  languageData: { commentTokens: { line: "\\*" } },
});

// ---- Lexical Highlight Style (uses CSS vars for neutral light/dark parity) ----

const neutralHighlight = HighlightStyle.define([
  { tag: tags.keyword, class: "cm-tok-kw" },
  { tag: tags.bool, class: "cm-tok-bool" },
  { tag: tags.comment, class: "cm-tok-comment" },
  { tag: tags.string, class: "cm-tok-str" },
  { tag: tags.number, class: "cm-tok-num" },
  { tag: tags.operator, class: "cm-tok-op" },
  { tag: tags.meta, class: "cm-tok-meta" },
  { tag: tags.labelName, class: "cm-tok-label" },
  { tag: tags.special(tags.variableName), class: "cm-lsp-var-primed" },
  { tag: tags.definition(tags.variableName), class: "cm-lsp-fn" },
  { tag: tags.variableName, class: "cm-tok-ident" },
]);

// ---- LSP Semantic Tokens Overlay ----

const setSemanticDecos = StateEffect.define();

const semanticDecosField = StateField.define({
  create() {
    return Decoration.none;
  },
  update(decos, tr) {
    let next = decos.map(tr.changes);
    for (const e of tr.effects) {
      if (e.is(setSemanticDecos)) next = e.value;
    }
    return next;
  },
  provide: (f) => EditorView.decorations.from(f),
});

const SEM_MARKS = {
  ns: Decoration.mark({ class: "cm-lsp-ns" }),
  kw: Decoration.mark({ class: "cm-lsp-kw" }),
  var: Decoration.mark({ class: "cm-lsp-var" }),
  varPrimed: Decoration.mark({ class: "cm-lsp-var-primed" }),
  const: Decoration.mark({ class: "cm-lsp-const" }),
  fn: Decoration.mark({ class: "cm-lsp-fn" }),
  fnStd: Decoration.mark({ class: "cm-lsp-fn-std" }),
  param: Decoration.mark({ class: "cm-lsp-param" }),
  op: Decoration.mark({ class: "cm-lsp-op" }),
  num: Decoration.mark({ class: "cm-lsp-num" }),
  str: Decoration.mark({ class: "cm-lsp-str" }),
  comment: Decoration.mark({ class: "cm-lsp-comment" }),
  prop: Decoration.mark({ class: "cm-lsp-prop" }),
  label: Decoration.mark({ class: "cm-lsp-label" }),
};

function markForSemanticToken(typeIdx, mods) {
  switch (typeIdx) {
    case 0: return SEM_MARKS.ns;
    case 1: return SEM_MARKS.kw;
    case 2: return (mods & 8) ? SEM_MARKS.varPrimed : SEM_MARKS.var;
    case 3: return SEM_MARKS.const;
    case 4: return (mods & 16) ? SEM_MARKS.fnStd : SEM_MARKS.fn;
    case 5: return SEM_MARKS.param;
    case 6: return SEM_MARKS.op;
    case 7: return SEM_MARKS.num;
    case 8: return SEM_MARKS.str;
    case 9: return SEM_MARKS.comment;
    case 10: return SEM_MARKS.prop;
    case 11: return SEM_MARKS.label;
    default: return null;
  }
}

function decodeSemanticTokens(doc, data) {
  if (!Array.isArray(data) || data.length === 0) return Decoration.none;
  const builder = new RangeSetBuilder();
  let line = 0;
  let ch = 0;
  let lastEnd = 0;
  for (let i = 0; i + 4 < data.length; i += 5) {
    const dLine = data[i];
    const dChar = data[i + 1];
    const len = data[i + 2];
    const typeIdx = data[i + 3];
    const mods = data[i + 4];
    line += dLine;
    ch = dLine === 0 ? ch + dChar : dChar;
    if (line + 1 > doc.lines || len <= 0) continue;
    const lineObj = doc.line(line + 1);
    const from = Math.min(lineObj.from + ch, lineObj.to);
    const to = Math.min(from + len, lineObj.to);
    if (to <= from || from < lastEnd) continue;
    const mark = markForSemanticToken(typeIdx, mods);
    if (mark) {
      builder.add(from, to, mark);
      lastEnd = to;
    }
  }
  return builder.finish();
}

function createSemanticTokensPlugin(uri) {
  return ViewPlugin.fromClass(
    class {
      constructor(view) {
        this.view = view;
        this.timer = 0;
        this.seq = 0;
        this.schedule(10);
      }
      update(update) {
        if (update.docChanged) this.schedule(35);
      }
      schedule(delay) {
        if (this.timer) clearTimeout(this.timer);
        this.timer = setTimeout(() => this.refresh(), delay);
      }
      async refresh() {
        const plugin = LSPPlugin.get(this.view);
        if (!plugin || !plugin.client.connected) return;
        const seq = ++this.seq;
        try {
          await plugin.client.initializing;
          plugin.client.sync();
          const snapDoc = this.view.state.doc;
          const res = await plugin.client.request("textDocument/semanticTokens/full", {
            textDocument: { uri },
          });
          if (seq !== this.seq || this.view.state.doc !== snapDoc) return;
          const decos = decodeSemanticTokens(snapDoc, res && res.data);
          this.view.dispatch({ effects: setSemanticDecos.of(decos) });
        } catch (_) {}
      }
      destroy() {
        if (this.timer) clearTimeout(this.timer);
      }
    }
  );
}

// ---- Multi-File Playground Workspace + Diagnostics + Quick-Fixes ----

class PlaygroundWorkspace extends Workspace {
  constructor(client) {
    super(client);
    this.files = [];
    this.views = new Map();
  }
  syncFiles() {
    const result = [];
    for (const file of this.files) {
      const view = file.getView();
      const plugin = view && LSPPlugin.get(view);
      if (plugin && !plugin.unsyncedChanges.empty) {
        result.push({
          file,
          prevDoc: file.doc,
          changes: plugin.unsyncedChanges,
        });
        file.doc = view.state.doc;
        file.version += 1;
        plugin.clear();
      }
    }
    return result;
  }
  openFile(uri, languageId, view) {
    this.views.set(uri, view);
    let file = this.getFile(uri);
    if (!file) {
      file = {
        uri,
        languageId,
        version: 1,
        doc: view.state.doc,
        getView: () => this.views.get(uri) || null,
      };
      this.files.push(file);
    }
    if (this.client.connected) this.client.didOpen(file);
  }
  closeFile(uri) {
    this.views.delete(uri);
    const idx = this.files.findIndex((f) => f.uri === uri);
    if (idx >= 0) this.files.splice(idx, 1);
    if (this.client.connected) this.client.didClose(uri);
  }
  connected() {
    for (const file of this.files) {
      const view = file.getView();
      const plugin = view && LSPPlugin.get(view);
      if (view) file.doc = view.state.doc;
      if (plugin) plugin.clear();
      file.version += 1;
      this.client.didOpen(file);
    }
  }
  async displayFile(uri) {
    const view = this.views.get(uri) || null;
    if (view) view.focus();
    return view;
  }
}

function lspSeverity(sev) {
  if (sev === 1) return "error";
  if (sev === 2) return "warning";
  return "info";
}

function posToOffset(doc, pos) {
  const lineNum = Math.max(1, Math.min(doc.lines, (pos.line | 0) + 1));
  const line = doc.line(lineNum);
  return Math.max(line.from, Math.min(line.to, line.from + (pos.character | 0)));
}

function applyWorkspaceEdit(workspace, edit) {
  if (!edit || !edit.changes) return;
  for (const [uri, edits] of Object.entries(edit.changes)) {
    const file = workspace.getFile(uri);
    const view = file && file.getView();
    if (!view || !Array.isArray(edits) || edits.length === 0) continue;
    const doc = view.state.doc;
    const changes = edits.map((e) => ({
      from: posToOffset(doc, e.range.start),
      to: posToOffset(doc, e.range.end),
      insert: e.newText,
    }));
    view.dispatch({ changes });
  }
}

function makeDiagnosticsHandler(onDiagnostics) {
  const seqByUri = new Map();
  return (client, params) => {
    const uri = params && params.uri;
    const file = uri && client.workspace.getFile(uri);
    const view = file && file.getView();
    const plugin = view && LSPPlugin.get(view);
    if (!view || !plugin) return false;

    const rawDiags = Array.isArray(params.diagnostics) ? params.diagnostics : [];
    if (onDiagnostics) onDiagnostics(uri, rawDiags);

    const doc = view.state.doc;
    const mapDiag = (item, actions) => {
      const from = posToOffset(doc, item.range.start);
      const to = Math.max(from, posToOffset(doc, item.range.end));
      const d = {
        from,
        to,
        severity: lspSeverity(item.severity ?? 1),
        source: item.source || "tiger-tla",
        message: item.message,
      };
      if (actions && actions.length > 0) d.actions = actions;
      return d;
    };

    const seq = (seqByUri.get(uri) || 0) + 1;
    seqByUri.set(uri, seq);
    view.dispatch(setDiagnostics(view.state, rawDiags.map((d) => mapDiag(d, null))));

    // Fetch quick-fix codeActions for diagnostics asynchronously.
    if (rawDiags.length === 0) return true;
    const snapDoc = doc;
    Promise.all(
      rawDiags.map(async (item) => {
        try {
          const actions = await client.request("textDocument/codeAction", {
            textDocument: { uri },
            range: item.range,
            context: { diagnostics: [item], only: ["quickfix"] },
          });
          if (!Array.isArray(actions) || actions.length === 0) return mapDiag(item, null);
          const cmActions = actions
            .filter((a) => a && a.title && a.edit)
            .map((a) => ({
              name: a.title,
              apply() {
                applyWorkspaceEdit(client.workspace, a.edit);
              },
            }));
          return mapDiag(item, cmActions);
        } catch (_) {
          return mapDiag(item, null);
        }
      })
    ).then((enriched) => {
      if (seqByUri.get(uri) !== seq || view.state.doc !== snapDoc) return;
      view.dispatch(setDiagnostics(view.state, enriched));
    });
    return true;
  };
}

// ---- Live Canvas <-> Editor State Binding ----

const setLiveDecosEffect = StateEffect.define();

const liveDecosField = StateField.define({
  create() {
    return Decoration.none;
  },
  update(decos, tr) {
    if (tr.docChanged) return Decoration.none;
    for (const e of tr.effects) {
      if (e.is(setLiveDecosEffect)) return e.value;
    }
    return decos;
  },
  provide: (f) => EditorView.decorations.from(f),
});

class InlineStateWidget extends WidgetType {
  constructor(text, kind) {
    super();
    this.text = text;
    this.kind = kind;
  }
  eq(other) {
    return other.text === this.text && other.kind === this.kind;
  }
  toDOM() {
    const span = document.createElement("span");
    span.className = `cm-live-badge cm-live-badge-${this.kind}`;
    span.setAttribute("aria-hidden", "true");
    span.textContent = this.text;
    return span;
  }
  ignoreEvent() {
    return true;
  }
}

function stripActionArgs(name) {
  if (!name) return null;
  const idx = String(name).indexOf("(");
  return (idx >= 0 ? String(name).slice(0, idx) : String(name)).trim() || null;
}

function parseDefBlocks(doc) {
  const blocks = new Map();
  const order = [];
  const varLines = [];
  let current = null;
  let lastNonBlank = 0;

  for (let ln = 1; ln <= doc.lines; ln++) {
    const line = doc.line(ln);
    const raw = line.text;
    const trimmed = raw.trim();

    if (/^====/.test(trimmed)) {
      if (current) {
        current.endLine = Math.max(current.startLine, lastNonBlank);
        current = null;
      }
      break;
    }
    if (/^\s*VARIABLES?\b/.test(raw)) {
      if (current) {
        current.endLine = Math.max(current.startLine, lastNonBlank);
        current = null;
      }
      varLines.push(ln);
      continue;
    }
    const defMatch = raw.match(/^([A-Za-z_][A-Za-z0-9_]*)(?:\s*\([^)]*\))?\s*==/);
    if (defMatch) {
      if (current) current.endLine = Math.max(current.startLine, lastNonBlank);
      const name = defMatch[1];
      current = {
        name,
        startLine: ln,
        endLine: ln,
        nameFrom: line.from,
        nameTo: line.from + name.length,
      };
      blocks.set(name, current);
      order.push(current);
      lastNonBlank = ln;
      continue;
    }
    // Also recognize PlusCal labels (`labelName:`) for PlusCal presets.
    const labelMatch = raw.match(/^\s+([A-Za-z_][A-Za-z0-9_]*)\s*:(?!=)/);
    if (labelMatch && !blocks.has(labelMatch[1])) {
      const name = labelMatch[1];
      const col = raw.indexOf(name);
      blocks.set(name, {
        name,
        startLine: ln,
        endLine: ln,
        nameFrom: line.from + col,
        nameTo: line.from + col + name.length,
      });
    }
    if (trimmed.length > 0 && !trimmed.startsWith("\\*")) lastNonBlank = ln;
  }
  if (current) current.endLine = Math.max(current.startLine, lastNonBlank);
  return { blocks, order, varLines };
}

function findIdentRangesOnLine(line, nameSet, includePrimed) {
  const out = [];
  const text = line.text;
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (ch === "\\" && text[i + 1] === "*") break;
    if (ch === "(" && text[i + 1] === "*") {
      const end = text.indexOf("*)", i + 2);
      if (end < 0) break;
      i = end + 2;
      continue;
    }
    if (ch === '"') {
      i++;
      while (i < text.length && text[i] !== '"') {
        if (text[i] === "\\") i++;
        i++;
      }
      i++;
      continue;
    }
    if ((ch >= "A" && ch <= "Z") || (ch >= "a" && ch <= "z") || ch === "_") {
      const start = i;
      i++;
      while (i < text.length && /[A-Za-z0-9_]/.test(text[i])) i++;
      const word = text.slice(start, i);
      let end = i;
      if (includePrimed && text[end] === "'") end++;
      if (nameSet.has(word)) {
        out.push({ from: line.from + start, to: line.from + end });
      }
      continue;
    }
    i++;
  }
  return out;
}

function compactValues(keys, stateValues, maxChars) {
  if (!stateValues || !keys || keys.length === 0) return "";
  const parts = [];
  let len = 0;
  for (const k of keys) {
    if (!(k in stateValues)) continue;
    const raw = String(stateValues[k]).replace(/\s+/g, " ").trim();
    const val = raw.length > 22 ? raw.slice(0, 21) + "…" : raw;
    const piece = `${k} = ${val}`;
    if (parts.length > 0 && len + piece.length + 2 > maxChars) {
      parts.push("…");
      break;
    }
    parts.push(piece);
    len += piece.length + 2;
  }
  return parts.join(", ");
}

function buildLiveDecorations(doc, payload) {
  if (!payload) return { decos: Decoration.none, scrollPos: null };
  const { blocks, varLines } = parseDefBlocks(doc);
  const items = [];
  let scrollPos = null;

  const baseAction = stripActionArgs(payload.actionName);
  const actionBlock = baseAction ? blocks.get(baseAction) : null;
  const changedSet = new Set(Array.isArray(payload.changedVars) ? payload.changedVars : []);
  const vals = payload.stateValues || {};

  // 1. Live snapshot widget + changed-var highlights on VARIABLES lines.
  if (varLines.length > 0) {
    for (const ln of varLines) {
      const line = doc.line(ln);
      if (changedSet.size > 0) {
        for (const r of findIdentRangesOnLine(line, changedSet, false)) {
          items.push(Decoration.mark({ class: "cm-live-var-hit" }).range(r.from, r.to));
        }
      }
    }
    const allKeys = Object.keys(vals);
    const snapText = compactValues(allKeys, vals, 60);
    if (snapText && !payload.isHoverPreview) {
      const lastVarLine = doc.line(varLines[varLines.length - 1]);
      items.push(
        Decoration.widget({
          widget: new InlineStateWidget(snapText, "state"),
          side: 1,
        }).range(lastVarLine.to)
      );
    }
  }

  // 2. Active action definition block + changed variable tokens + delta pill.
  if (actionBlock) {
    const lineCls = payload.isHoverPreview ? "cm-live-action-line is-preview" : "cm-live-action-line";
    for (let ln = actionBlock.startLine; ln <= actionBlock.endLine; ln++) {
      const line = doc.line(ln);
      items.push(Decoration.line({ class: lineCls }).range(line.from));
      if (changedSet.size > 0) {
        for (const r of findIdentRangesOnLine(line, changedSet, true)) {
          items.push(Decoration.mark({ class: "cm-live-var-hit" }).range(r.from, r.to));
        }
      }
    }
    items.push(Decoration.mark({ class: "cm-live-action-name" }).range(actionBlock.nameFrom, actionBlock.nameTo));
    scrollPos = doc.line(actionBlock.startLine).from;

    if (!payload.isHoverPreview && changedSet.size > 0 && baseAction !== "Init") {
      const deltaText = compactValues([...changedSet], vals, 48);
      if (deltaText) {
        const hdrLine = doc.line(actionBlock.startLine);
        items.push(
          Decoration.widget({
            widget: new InlineStateWidget(`→ ${deltaText}`, "delta"),
            side: 1,
          }).range(hdrLine.to)
        );
      }
    }

    // Also highlight the action's dispatch mention inside Next == ...
    const nextBlock = blocks.get("Next");
    if (nextBlock && baseAction !== "Init" && baseAction !== "Next") {
      const actSet = new Set([baseAction]);
      for (let ln = nextBlock.startLine; ln <= nextBlock.endLine; ln++) {
        for (const r of findIdentRangesOnLine(doc.line(ln), actSet, false)) {
          items.push(Decoration.mark({ class: "cm-live-action-ref" }).range(r.from, r.to));
        }
      }
    }
  }

  // 3. Violated rule block on the breaking step.
  const brokenName = payload.violatedName ? stripActionArgs(payload.violatedName) : null;
  const brokenBlock = brokenName ? blocks.get(brokenName) : null;
  if (brokenBlock && !payload.isHoverPreview) {
    for (let ln = brokenBlock.startLine; ln <= brokenBlock.endLine; ln++) {
      items.push(Decoration.line({ class: "cm-live-violated-line" }).range(doc.line(ln).from));
    }
    const hdrLine = doc.line(brokenBlock.startLine);
    items.push(
      Decoration.widget({
        widget: new InlineStateWidget("× broken here", "broken"),
        side: 1,
      }).range(hdrLine.to)
    );
  }

  return { decos: Decoration.set(items, true), scrollPos };
}

// ---- Theme (inherits playground CSS custom properties) ----

const playgroundTheme = EditorView.theme({
  "&": {
    height: "100%",
    backgroundColor: "var(--bg)",
    color: "var(--text)",
    fontSize: "13px",
  },
  ".cm-scroller": {
    fontFamily: "var(--mono)",
    lineHeight: "1.52",
    overflow: "auto",
  },
  ".cm-content": {
    padding: "8px 0",
    caretColor: "var(--accent)",
  },
  ".cm-line": {
    padding: "0 10px 0 6px",
  },
  ".cm-gutters": {
    backgroundColor: "var(--surface)",
    color: "var(--muted)",
    borderRight: "1px solid var(--line)",
    userSelect: "none",
  },
  ".cm-activeLineGutter": {
    backgroundColor: "var(--active-line)",
    color: "var(--text)",
  },
  ".cm-activeLine": {
    backgroundColor: "var(--active-line)",
  },
  ".cm-cursor, .cm-dropCursor": {
    borderLeftColor: "var(--accent)",
    borderLeftWidth: "2px",
  },
  "&.cm-focused .cm-selectionBackground, .cm-selectionBackground": {
    backgroundColor: "var(--selection-bg)",
  },
  ".cm-tooltip": {
    backgroundColor: "var(--bg)",
    color: "var(--text)",
    border: "1px solid var(--line)",
    borderRadius: "6px",
    boxShadow: "0 4px 16px rgba(0, 0, 0, 0.14)",
    fontSize: "12.5px",
  },
  ".cm-tooltip-hover": {
    maxWidth: "460px",
    padding: "6px 10px",
  },
  ".cm-tooltip-autocomplete > ul > li[aria-selected]": {
    backgroundColor: "var(--accent)",
    color: "#ffffff",
  },
  ".cm-diagnostic-error": {
    borderLeft: "3px solid var(--err)",
  },
  ".cm-diagnostic-warning": {
    borderLeft: "3px solid var(--warn)",
  },
  ".cm-diagnosticAction": {
    backgroundColor: "var(--surface)",
    color: "var(--text)",
    border: "1px solid var(--line)",
    borderRadius: "4px",
    padding: "2px 7px",
    marginLeft: "6px",
    cursor: "pointer",
    fontSize: "11.5px",
  },
  ".cm-diagnosticAction:hover": {
    borderColor: "var(--accent)",
    color: "var(--accent)",
  },
  ".cm-lintRange-error": {
    backgroundImage: "none",
    textDecoration: "underline wavy var(--err)",
    textUnderlineOffset: "2px",
  },
  ".cm-lintRange-warning": {
    backgroundImage: "none",
    textDecoration: "underline wavy var(--warn)",
    textUnderlineOffset: "2px",
  },
});

const SPEC_URI = "file:///playground/Spec.tla";
const CFG_URI = "file:///playground/Spec.cfg";

function createPlaygroundWorkspace(opts) {
  let workspaceRef = null;
  const semPlugins = [];

  const client = new LSPClient({
    rootUri: "file:///playground",
    timeout: 5000,
    workspace: (c) => {
      workspaceRef = new PlaygroundWorkspace(c);
      return workspaceRef;
    },
    notificationHandlers: {
      "textDocument/publishDiagnostics": makeDiagnosticsHandler(opts.onDiagnostics),
    },
    extensions: [
      serverCompletion(),
      hoverTooltips({ hoverTime: 220 }),
      signatureHelp(),
      serverDiagnostics(),
      keymap.of([...jumpToDefinitionKeymap, ...findReferencesKeymap]),
    ],
  });

  const runKey = keymap.of([
    {
      key: "Mod-Enter",
      run: () => {
        if (opts.onRunCheck) opts.onRunCheck();
        return true;
      },
    },
    {
      key: "Mod-Shift-Enter",
      run: () => {
        if (opts.onRunCheckPlay) opts.onRunCheckPlay();
        return true;
      },
    },
  ]);

  let lastHoverAction = null;
  const actionHoverHandlers = EditorView.domEventHandlers({
    mousemove(ev, view) {
      if (!opts.onHoverAction) return false;
      const pos = view.posAtCoords({ x: ev.clientX, y: ev.clientY });
      let found = null;
      if (pos != null) {
        const line = view.state.doc.lineAt(pos);
        const col = pos - line.from;
        const text = line.text;
        if (col >= 0 && col < text.length && /[A-Za-z0-9_]/.test(text[col])) {
          let s = col, e = col;
          while (s > 0 && /[A-Za-z0-9_]/.test(text[s - 1])) s--;
          while (e < text.length && /[A-Za-z0-9_]/.test(text[e])) e++;
          const word = text.slice(s, e);
          if (word && word !== "Init" && word !== "Next" && word !== "Spec" && word !== "vars") {
            const { blocks } = parseDefBlocks(view.state.doc);
            if (blocks.has(word)) found = word;
          }
        }
      }
      if (found !== lastHoverAction) {
        lastHoverAction = found;
        opts.onHoverAction(found);
      }
      return false;
    },
    mouseleave() {
      if (lastHoverAction !== null) {
        lastHoverAction = null;
        if (opts.onHoverAction) opts.onHoverAction(null);
      }
      return false;
    },
  });

  const cmdClickDef = EditorView.domEventHandlers({
    mousedown(ev, view) {
      if (!(ev.metaKey || ev.ctrlKey) || ev.button !== 0) return false;
      const pos = view.posAtCoords({ x: ev.clientX, y: ev.clientY });
      if (pos == null) return false;
      view.dispatch({ selection: { anchor: pos } });
      jumpToDefinition(view);
      ev.preventDefault();
      return true;
    },
  });

  function makeView(parent, docText, uri, langId, langExt, onChange, ariaLabel, extraExts = []) {
    const semPlugin = createSemanticTokensPlugin(uri);
    semPlugins.push(semPlugin);
    const view = new EditorView({
      parent,
      state: EditorState.create({
        doc: docText || "",
        extensions: [
          runKey,
          lineNumbers(),
          highlightActiveLineGutter(),
          highlightActiveLine(),
          history(),
          drawSelection(),
          bracketMatching(),
          autocompletion({ activateOnTyping: true }),
          lintGutter(),
          linter(null),
          langExt,
          syntaxHighlighting(neutralHighlight),
          semanticDecosField,
          semPlugin,
          playgroundTheme,
          client.plugin(uri, langId),
          cmdClickDef,
          ...extraExts,
          EditorView.contentAttributes.of({ "aria-label": ariaLabel }),
          EditorView.updateListener.of((u) => {
            if (u.docChanged && onChange) onChange(u.state.doc.toString());
          }),
          keymap.of([
            ...defaultKeymap,
            ...historyKeymap,
            ...completionKeymap,
            indentWithTab,
          ]),
        ],
      }),
    });
    const acObserver = new MutationObserver(() => {
      const ul = view.dom.querySelector(".cm-tooltip-autocomplete > ul:not([tabindex])");
      if (ul) ul.setAttribute("tabindex", "0");
    });
    acObserver.observe(view.dom, { childList: true, subtree: true });
    return view;
  }

  const tlaView = makeView(
    opts.tlaParent,
    opts.initialTla,
    SPEC_URI,
    "tlaplus",
    tlaLanguage,
    opts.onTlaChange,
    "TLA+ specification",
    [liveDecosField, actionHoverHandlers]
  );
  const cfgView = makeView(
    opts.cfgParent,
    opts.initialCfg,
    CFG_URI,
    "tlaplus-cfg",
    cfgLanguage,
    opts.onCfgChange,
    "TLC configuration"
  );

  function refreshAllSemantics() {
    for (const view of [tlaView, cfgView]) {
      for (const sp of semPlugins) {
        const inst = view.plugin(sp);
        if (inst) inst.schedule(15);
      }
    }
  }

  let connectedFlag = false;

  function disconnectClient() {
    connectedFlag = false;
    try {
      client.disconnect();
    } catch (_) {}
    client.transport = null;
  }

  function connectClient(transport) {
    if (connectedFlag || client.transport) disconnectClient();
    connectedFlag = true;
    client.connect(transport);
    client.initializing
      .then(() => {
        if (connectedFlag) refreshAllSemantics();
      })
      .catch(() => {});
  }

  return {
    SPEC_URI,
    CFG_URI,
    client,
    tlaView,
    cfgView,
    isConnected() {
      return connectedFlag && !!client.transport;
    },
    disconnect: disconnectClient,
    connect: connectClient,
    reconnect: connectClient,
    getTla() {
      return tlaView.state.doc.toString();
    },
    getCfg() {
      return cfgView.state.doc.toString();
    },
    setDocs(tla, cfg) {
      tlaView.dispatch({
        changes: { from: 0, to: tlaView.state.doc.length, insert: tla || "" },
      });
      cfgView.dispatch({
        changes: { from: 0, to: cfgView.state.doc.length, insert: cfg || "" },
      });
      if (connectedFlag && client.connected) {
        client.sync();
        refreshAllSemantics();
      }
    },
    setLiveHighlight(payload) {
      const { decos, scrollPos } = buildLiveDecorations(tlaView.state.doc, payload);
      const effects = [setLiveDecosEffect.of(decos)];
      if (scrollPos != null && payload && !payload.isHoverPreview && !tlaView.hasFocus) {
        effects.push(EditorView.scrollIntoView(scrollPos, { y: "center" }));
      }
      tlaView.dispatch({ effects });
    },
    refreshAllSemantics,
  };
}

window.TigerTlaEditor = { createPlaygroundWorkspace };
