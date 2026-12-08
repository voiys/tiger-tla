// Interactive "Learn TLA+ by example" guide + syntax cheat sheet + verified official references.

const LESSONS = [
  {
    id: "states",
    title: "1. States and transitions",
    body: "A spec declares your variables, a starting state (Init), and the allowed moves (Next). A prime like lamp' means the value of lamp after that step.",
    examples: [
      { id: "light-switch", label: "Light switch" },
      { id: "turnstile", label: "Subway turnstile" },
      { id: "traffic-light", label: "Traffic light", play: true },
    ],
    doc: { label: "Learn TLA+: Core TLA+", url: "https://learntla.com/core/tla.html" },
  },
  {
    id: "rules",
    title: "2. Rules and sneaky bugs",
    body: "An INVARIANT is a rule that must stay true in every reachable state. tiger-tla explores every interleaving and highlights the shortest failing path when a rule breaks.",
    examples: [
      { id: "last-ticket", label: "Two buyers, one ticket" },
      { id: "double-charge", label: "Double-click checkout" },
      { id: "stale-cache", label: "Stale cache" },
    ],
    doc: { label: "Learn TLA+: Operators", url: "https://learntla.com/core/operators.html" },
  },
  {
    id: "stuck",
    title: "3. Dead ends (getting stuck)",
    body: "With Check deadlock enabled, the checker flags any reachable state where no next action is allowed—such as two people each holding a key the other needs.",
    examples: [
      { id: "two-key-vault", label: "Two-key vault" },
      { id: "room-capacity", label: "Jammed exit door" },
      { id: "philosophers", label: "Dining philosophers" },
    ],
    doc: { label: "tlaplus/Examples: DiningPhilosophers", url: "https://github.com/tlaplus/Examples/tree/master/specifications/DiningPhilosophers" },
  },
  {
    id: "loops",
    title: "4. Endless loops and fairness",
    body: "Sometimes no rule breaks, yet a promised outcome never happens because the system loops forever. <> means \"eventually\", and fairness forces waiting steps to get a turn.",
    examples: [
      { id: "starved-elevator", label: "Elevator skipping floor 3" },
      { id: "starvation", label: "Unfair lock" },
      { id: "starvation-fixed", label: "Fair lock (fixed)" },
    ],
    doc: { label: "Learn TLA+: Temporal logic", url: "https://learntla.com/core/temporal-logic.html" },
  },
  {
    id: "pluscal",
    title: "5. Imperative code with PlusCal",
    body: "Prefer while loops, assignments, and await statements? Write PlusCal inside a (* --algorithm ... *) block—tiger-tla translates it to TLA+ automatically before checking.",
    examples: [
      { id: "pluscal-peterson", label: "Peterson's lock" },
      { id: "pluscal-naive-lock", label: "Naive lock (buggy)" },
      { id: "pluscal-bank", label: "ATM overdraft" },
    ],
    doc: { label: "Official PlusCal manual (PDF)", url: "https://lamport.azurewebsites.net/tla/p-manual.pdf" },
  },
  {
    id: "scale",
    title: "6. Huge state spaces and proofs",
    body: "When starting domains reach millions, Symbolic proof checks rules for every size at once, and Symmetry reduction collapses interchangeable nodes into one shape.",
    examples: [
      { id: "symbolic-bank", label: "Conserved bank (proof)" },
      { id: "auto-symmetry", label: "8-node symmetry" },
      { id: "auto-symmetry-locks", label: "5-client lock" },
    ],
    doc: { label: "Lamport's TLA+ learning resources", url: "https://lamport.azurewebsites.net/tla/learning.html" },
  },
];

const SYNTAX_ROWS = [
  ["/\\", "and (bulleted list or inline)", 'northSouth = "green" /\\ eastWest = "red"'],
  ["\\/", "or (choose any enabled branch)", "TurnOn \\/ TurnOff"],
  ["x'", "next value of variable x", "tickets' = tickets - 1"],
  ["UNCHANGED", "variable stays the same this step", "UNCHANGED <<tickets, bob>>"],
  ["\\in", "is a member of a set", 'lamp \\in {"off", "on"}'],
  ["#", "not equal (same as /=)", 'reader # "idle"'],
  ["~", "logical not", '~(northSouth = "green" /\\ eastWest = "green")'],
  ["=>", "if ... then (implication)", 'gate = "open" => coins > 0'],
  ["\\E x \\in S", "there exists an x in S", "\\E p \\in Workers : Enter(p)"],
  ["\\A x \\in S", "for every x in S", "\\A p \\in Workers : clock[p] <= Max"],
  ["<>P", "P eventually becomes true", "<>(~floor3Waiting)"],
  ["[f EXCEPT ![k] = v]", "copy of map f with key k set to v", '[status EXCEPT ![p] = "waiting"]'],
];

const OFFICIAL_LINKS = [
  { label: "Learn TLA+", url: "https://learntla.com/" },
  { label: "Lamport's TLA+ Course", url: "https://lamport.azurewebsites.net/tla/learning.html" },
  { label: "Syntax Summary (PDF)", url: "https://lamport.azurewebsites.net/tla/summary.pdf" },
  { label: "tlaplus/Examples", url: "https://github.com/tlaplus/Examples" },
];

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

function renderLessons(onPick) {
  return h("ol", { class: "learn-lessons" },
    LESSONS.map((lesson) => h("li", { class: "learn-card" },
      h("div", { class: "learn-card-head" },
        h("h3", null, lesson.title),
        h("a", { class: "bench-link learn-doc-link", href: lesson.doc.url, target: "_blank", rel: "noopener" }, `${lesson.doc.label} ↗`),
      ),
      h("p", { class: "learn-card-body" }, lesson.body),
      h("div", { class: "learn-chips" },
        lesson.examples.map((ex) => {
          const btn = h("button", { type: "button", class: "btn btn-small learn-chip" },
            ex.play ? "▶ " : "", ex.label);
          btn.addEventListener("click", () => onPick(ex.id, !!ex.play));
          return btn;
        }),
      ),
    )),
  );
}

function renderSyntax() {
  return h("div", { class: "bench-table-wrap", tabindex: "0", role: "region", "aria-label": "TLA+ syntax cheat sheet" },
    h("table", { class: "bench-table learn-syntax-table" },
      h("thead", null, h("tr", null,
        h("th", { scope: "col" }, "Symbol"),
        h("th", { scope: "col" }, "Meaning"),
        h("th", { scope: "col" }, "Example"),
      )),
      h("tbody", null, SYNTAX_ROWS.map(([sym, meaning, ex]) => h("tr", null,
        h("td", { class: "bench-num learn-sym" }, sym),
        h("td", null, meaning),
        h("td", { class: "bench-num learn-ex" }, ex),
      ))),
    ),
  );
}

export function mountLearn(bodyEl, { onPickExample, initialTab = "lessons" } = {}) {
  const tabs = [
    { id: "lessons", label: "By example", render: () => renderLessons(onPickExample) },
    { id: "syntax", label: "Syntax cheat sheet", render: () => renderSyntax() },
  ];
  let active = tabs.some((t) => t.id === initialTab) ? initialTab : "lessons";
  const panel = h("div", { class: "bench-panel", role: "tabpanel" });
  const tabBtns = [];

  function selectTab(id) {
    active = id;
    for (const b of tabBtns) {
      const on = b.dataset.tab === id;
      b.setAttribute("aria-selected", String(on));
      b.tabIndex = on ? 0 : -1;
    }
    panel.replaceChildren(tabs.find((t) => t.id === id).render());
  }

  const tablist = h("div", { class: "bench-tabs", role: "tablist", "aria-label": "Learn views" },
    tabs.map((t) => {
      const btn = h("button", {
        type: "button",
        class: "bench-tab",
        role: "tab",
        "data-tab": t.id,
        "aria-selected": String(t.id === active),
      }, t.label);
      btn.addEventListener("click", () => selectTab(t.id));
      tabBtns.push(btn);
      return btn;
    }),
  );

  const footer = h("div", { class: "bench-foot learn-foot" },
    h("span", { class: "bench-meta" }, "Official references:"),
    h("div", { class: "learn-links" },
      OFFICIAL_LINKS.map((l) => h("a", { class: "bench-link", href: l.url, target: "_blank", rel: "noopener" }, `${l.label} ↗`)),
    ),
  );

  bodyEl.replaceChildren(tablist, panel, footer);
  selectTab(active);
}
