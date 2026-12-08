// Live benchmark modal: fetches bench/PROGRESSION.md (staged beside index.html or raw GitHub)
// and renders its Markdown tables cleanly with tabular numerals and proportional timing bars.

const LOCAL_URL = "./PROGRESSION.md";
const RAW_URL = "https://raw.githubusercontent.com/voiys/tiger-tla/main/bench/PROGRESSION.md";
const GITHUB_URL = "https://github.com/voiys/tiger-tla/blob/main/bench/PROGRESSION.md";

function stripMd(cell) {
  return String(cell ?? "")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .trim();
}

function parseTable(lines) {
  const rows = [];
  for (const raw of lines) {
    const line = raw.trim();
    if (!line.startsWith("|")) {
      if (rows.length > 0) break;
      continue;
    }
    const cells = line.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
    rows.push(cells);
  }
  if (rows.length < 3) return null;
  const headers = rows[0].map(stripMd);
  const body = rows.slice(2).map((r) => r.map(stripMd));
  return { headers, rows: body };
}

function extractSection(md, headingRe) {
  const lines = md.split(/\r?\n/);
  let start = -1;
  let level = 0;
  for (let i = 0; i < lines.length; i++) {
    const m = lines[i].match(/^(#{1,4})\s+(.+)$/);
    if (m && headingRe.test(m[2])) {
      start = i + 1;
      level = m[1].length;
      break;
    }
  }
  if (start < 0) return [];
  const out = [];
  for (let i = start; i < lines.length; i++) {
    const m = lines[i].match(/^(#{1,4})\s+/);
    if (m && m[1].length <= level) break;
    out.push(lines[i]);
  }
  return out;
}

function parseNum(str) {
  const m = String(str ?? "").replace(/,/g, "").match(/-?\d+(?:\.\d+)?/);
  return m ? Number(m[0]) : NaN;
}

function parseProgressionMarkdown(md) {
  const hostMatch = md.match(/^\s*-\s*\*\*Host:\*\*\s*(.+)$/m);
  const latestMatch = md.match(/^##\s+Latest Same-Machine Boat Leaderboard\s*\(([^)]+)\)/m);
  const suite2Lines = extractSection(md, /^Suite 2:/i);
  const suite1Lines = extractSection(md, /^Suite 1:/i);
  const historyLines = extractSection(md, /^Progression History/i);

  return {
    host: hostMatch ? stripMd(hostMatch[1]) : "",
    tag: latestMatch ? stripMd(latestMatch[1]) : "",
    suite2: parseTable(suite2Lines),
    suite1: parseTable(suite1Lines),
    history: parseTable(historyLines),
  };
}

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.className = v;
      else el.setAttribute(k, String(v));
    }
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

function renderSummary(data) {
  const s2 = data.suite2;
  if (!s2) return null;
  const tiger = s2.rows.find((r) => /tiger-tla/i.test(r[0]));
  if (!tiger) return null;
  const totalMs = parseNum(tiger[3]);
  const totalText = Number.isFinite(totalMs) ? `${(totalMs / 1000).toFixed(2)} s` : tiger[3];
  const vsTlc = tiger[4] || "–";
  const ram = tiger[5] ? `${tiger[5]} MB` : "–";

  return h("dl", { class: "bench-stats" },
    h("div", { class: "bench-stat" }, h("dt", null, "vs Java TLC"), h("dd", { class: "bench-num is-accent" }, vsTlc)),
    h("div", { class: "bench-stat" }, h("dt", null, "12-model total"), h("dd", { class: "bench-num" }, totalText)),
    h("div", { class: "bench-stat" }, h("dt", null, "Peak RAM"), h("dd", { class: "bench-num" }, ram)),
  );
}

function renderLeaderboard(table, { timeCol, passedCol, extraCols }) {
  if (!table || !table.rows.length) {
    return h("p", { class: "bench-empty" }, "No benchmark rows found.");
  }
  const times = table.rows.map((r) => parseNum(r[timeCol])).filter((n) => Number.isFinite(n) && n > 0);
  const maxTime = Math.max(...times, 1);

  const headCells = [
    h("th", { scope: "col" }, "Checker"),
    h("th", { scope: "col", class: "is-num" }, "Passed"),
    h("th", { scope: "col", class: "is-bar" }, "Total time"),
    ...extraCols.map((c) => h("th", { scope: "col", class: "is-num" }, c.label)),
  ];

  const bodyRows = table.rows.map((r) => {
    const isTiger = /tiger-tla/i.test(r[0]);
    const ms = parseNum(r[timeCol]);
    const pct = Number.isFinite(ms) ? Math.max(4, Math.round((ms / maxTime) * 100)) : 0;
    const incomplete = r[passedCol] && !/^(\d+)\/\1$/.test(r[passedCol]);
    const bar = h("div", { class: "bench-bar-cell" },
      h("div", { class: "bench-bar-track", "aria-hidden": "true" },
        h("div", { class: "bench-bar-fill" + (isTiger ? " is-tiger" : ""), style: `width:${pct}%` })),
      h("span", { class: "bench-num" }, Number.isFinite(ms) ? `${ms.toLocaleString("en-US", { maximumFractionDigits: 1 })} ms` : r[timeCol]),
    );
    return h("tr", { class: (isTiger ? "is-tiger" : "") + (incomplete ? " is-incomplete" : "") },
      h("td", { class: "bench-name" }, r[0]),
      h("td", { class: "is-num bench-num" }, r[passedCol]),
      h("td", { class: "is-bar" }, bar),
      ...extraCols.map((c) => h("td", { class: "is-num bench-num" }, c.format ? c.format(r[c.index]) : (r[c.index] || "–"))),
    );
  });

  return h("div", { class: "bench-table-wrap", tabindex: "0", role: "region", "aria-label": "Benchmark results" },
    h("table", { class: "bench-table" },
      h("thead", null, h("tr", null, headCells)),
      h("tbody", null, bodyRows),
    ),
  );
}

function renderProgression(table) {
  if (!table || !table.rows.length) {
    return h("p", { class: "bench-empty" }, "No progression history found.");
  }
  const rows = table.rows.slice().reverse();
  const times = rows.map((r) => parseNum(r[5])).filter((n) => Number.isFinite(n) && n > 0);
  const maxTime = Math.max(...times, 1);

  return h("div", { class: "bench-table-wrap", tabindex: "0", role: "region", "aria-label": "Progression history" },
    h("table", { class: "bench-table" },
      h("thead", null, h("tr", null,
        h("th", { scope: "col" }, "Wave"),
        h("th", { scope: "col", class: "is-bar" }, "Suite 2 (8w)"),
        h("th", { scope: "col", class: "is-num" }, "Speedup"),
        h("th", { scope: "col", class: "is-num" }, "Peak RAM"),
      )),
      h("tbody", null, rows.map((r, i) => {
        const latest = i === 0;
        const ms = parseNum(r[5]);
        const pct = Number.isFinite(ms) ? Math.max(4, Math.round((ms / maxTime) * 100)) : 0;
        return h("tr", { class: latest ? "is-tiger" : null },
          h("td", { class: "bench-name" }, r[2]),
          h("td", { class: "is-bar" },
            h("div", { class: "bench-bar-cell" },
              h("div", { class: "bench-bar-track", "aria-hidden": "true" },
                h("div", { class: "bench-bar-fill" + (latest ? " is-tiger" : ""), style: `width:${pct}%` })),
              h("span", { class: "bench-num" }, Number.isFinite(ms) ? `${ms.toLocaleString("en-US", { maximumFractionDigits: 1 })} ms` : r[5]),
            )),
          h("td", { class: "is-num bench-num" }, r[6]),
          h("td", { class: "is-num bench-num" }, r[8]),
        );
      })),
    ),
  );
}

let cachedData = null;

async function fetchBenchmarks() {
  if (cachedData) return cachedData;
  for (const url of [LOCAL_URL, RAW_URL]) {
    try {
      const res = await fetch(url, { cache: "no-cache" });
      if (!res.ok) continue;
      const text = await res.text();
      if (!text.includes("Progression History")) continue;
      cachedData = parseProgressionMarkdown(text);
      return cachedData;
    } catch (_) {}
  }
  throw new Error("Could not load PROGRESSION.md");
}

export function prefetchBenchmarks() {
  fetchBenchmarks().catch(() => {});
}

export async function mountBenchmarks(bodyEl) {
  bodyEl.replaceChildren(h("p", { class: "bench-loading" }, "Loading latest benchmark results…"));
  try {
    const data = await fetchBenchmarks();
    const tabs = [
      {
        id: "suite2",
        label: "Real-world (12 models)",
        render: () => renderLeaderboard(data.suite2, {
          timeCol: 3,
          passedCol: 2,
          extraCols: [
            { label: "vs TLC", index: 4 },
            { label: "RAM", index: 5, format: (v) => (v ? `${v} MB` : "–") },
          ],
        }),
      },
      {
        id: "suite1",
        label: "Fast suite (5 models)",
        render: () => renderLeaderboard(data.suite1, {
          timeCol: 2,
          passedCol: 1,
          extraCols: [
            { label: "RAM", index: 3, format: (v) => (v ? `${v} MB` : "–") },
          ],
        }),
      },
      {
        id: "progression",
        label: "Progression",
        render: () => renderProgression(data.history),
      },
    ];

    let activeTab = tabs[0].id;
    const panel = h("div", { class: "bench-panel", role: "tabpanel" });
    const tabBtns = [];

    function selectTab(id) {
      activeTab = id;
      for (const b of tabBtns) {
        const on = b.dataset.tab === id;
        b.setAttribute("aria-selected", String(on));
        b.tabIndex = on ? 0 : -1;
      }
      const tab = tabs.find((t) => t.id === id);
      panel.replaceChildren(tab.render());
    }

    const tablist = h("div", { class: "bench-tabs", role: "tablist", "aria-label": "Benchmark views" },
      tabs.map((t) => {
        const btn = h("button", {
          type: "button",
          class: "bench-tab",
          role: "tab",
          "data-tab": t.id,
          "aria-selected": String(t.id === activeTab),
        }, t.label);
        btn.addEventListener("click", () => selectTab(t.id));
        tabBtns.push(btn);
        return btn;
      }),
    );

    const meta = [data.host, data.tag].filter(Boolean).join(" · ");
    bodyEl.replaceChildren(
      renderSummary(data),
      tablist,
      panel,
      h("div", { class: "bench-foot" },
        meta ? h("span", { class: "bench-meta" }, meta) : null,
        h("a", { class: "bench-link", href: GITHUB_URL, target: "_blank", rel: "noopener" }, "Full PROGRESSION.md on GitHub ↗"),
      ),
    );
    selectTab(activeTab);
  } catch (err) {
    bodyEl.replaceChildren(
      h("p", { class: "bench-empty" }, "Could not load the live benchmark table right now."),
      h("p", { class: "bench-foot" },
        h("a", { class: "bench-link", href: GITHUB_URL, target: "_blank", rel: "noopener" }, "Open PROGRESSION.md on GitHub ↗"),
      ),
    );
  }
}
