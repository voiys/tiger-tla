// TLA+ state text helpers. Pure: no DOM, runs in Node and in the browser.
// Moved verbatim from visualizer.js (parseStateText, oneLine, splitTop, parseStruct, diffEntries).

export const oneLine = (v) => String(v).replace(/\s+/g, " ");

/** "/\ a = 1\n/\ b = <<2>>" -> { a: "1", b: "<<2>>" }. Continuation lines join with "\n". */
export function parseStateText(text) {
  const vals = {};
  let last = null;
  for (const line of String(text).split("\n")) {
    const m = line.match(/^(?:\/\\ )?([A-Za-z_][A-Za-z0-9_]*) = (.*)$/);
    if (m) { vals[m[1]] = m[2]; last = m[1]; }
    else if (last !== null && line.trim() !== "") vals[last] += "\n" + line.trim();
  }
  return vals;
}

export function splitTop(str, sep) {
  const out = [];
  let depth = 0, start = 0, inStr = false;
  for (let i = 0; i < str.length; i++) {
    const c = str[i];
    if (inStr) { if (c === "\\") i++; else if (c === '"') inStr = false; continue; }
    if (c === '"') { inStr = true; continue; }
    if (c === "(" || c === "[" || c === "{") depth++;
    else if (c === ")" || c === "]" || c === "}") depth--;
    else if (c === "<" && str[i + 1] === "<") { depth++; i++; }
    else if (c === ">" && str[i + 1] === ">") { depth--; i++; }
    else if (depth === 0 && str.startsWith(sep, i)) { out.push(str.slice(start, i)); start = i + sep.length; i += sep.length - 1; }
  }
  out.push(str.slice(start));
  return out;
}

/** TLC function "(k :> v @@ ...)", record "[k |-> v, ...]" or sequence "<<a, b>>" -> entries, else null. */
export function parseStruct(value) {
  const v = oneLine(value).trim();
  if (v.length < 4) return null;
  if (v[0] === "(" && v[v.length - 1] === ")") {
    const parts = splitTop(v.slice(1, -1), " @@ ").map((p) => splitTop(p, " :> "));
    if (parts.every((p) => p.length === 2)) return { type: "fn", entries: parts.map(([k, x]) => [k.trim(), x.trim()]) };
    return null;
  }
  if (v[0] === "[" && v[v.length - 1] === "]") {
    const parts = splitTop(v.slice(1, -1), ", ").map((p) => splitTop(p, " |-> "));
    if (parts.every((p) => p.length === 2)) return { type: "rec", entries: parts.map(([k, x]) => [k.trim(), x.trim()]) };
    return null;
  }
  if (v.startsWith("<<") && v.endsWith(">>") && v.length > 4) {
    return { type: "seq", entries: splitTop(v.slice(2, -2), ", ").map((x, i) => [String(i + 1), x.trim()]) };
  }
  return null;
}

/** What changed between two values of one variable, narrowed to the changed entry when possible. */
export function diffEntries(name, oldV, newV, depth = 0) {
  const whole = [{ label: name, old: oldV === null ? null : oneLine(oldV), value: oneLine(newV) }];
  if (oldV === null || depth > 2) return whole;
  const a = parseStruct(oldV), b = parseStruct(newV);
  if (!a || !b || a.type !== b.type || a.entries.length !== b.entries.length) return whole;
  const out = [];
  for (let i = 0; i < a.entries.length; i++) {
    if (a.entries[i][0] !== b.entries[i][0]) return whole;
    if (a.entries[i][1] === b.entries[i][1]) continue;
    const key = b.entries[i][0];
    const label = b.type === "rec" ? `${name}.${key}` : `${name}[${key}]`;
    out.push(...diffEntries(label, a.entries[i][1], b.entries[i][1], depth + 1));
    if (out.length > 2) return whole;
  }
  return out.length ? out : whole;
}
