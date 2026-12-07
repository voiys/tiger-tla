(() => {
  const presets = window.TIGER_TLA_PRESETS || [];
  const $ = (id) => document.getElementById(id);

  const presetPicker = $("preset-picker");
  const presetTrigger = $("preset-trigger");
  const presetTriggerLabel = $("preset-trigger-label");
  const presetMenu = $("preset-menu");
  const presetSearch = $("preset-search");
  const presetList = $("preset-list");
  const presetNote = $("preset-note");
  const presetHint = $("preset-hint");

  const tlaHost = $("tla-editor");
  const cfgHost = $("cfg-editor");
  const pcalIndicator = $("pcal-indicator");
  const specDiagStatus = $("spec-diag-status");
  const cfgDiagStatus = $("cfg-diag-status");

  const optDeadlock = $("opt-deadlock");
  const optSymbolic = $("opt-symbolic");
  const optSymmetry = $("opt-symmetry");
  const optDiffOnly = $("opt-diff-only");
  const btnRun = $("btn-run");
  const btnShare = $("btn-share");
  const btnCopyInstall = $("btn-copy-install");
  const installCmd = $("install-cmd");
  const engineStatus = $("engine-status");

  const verdictCard = $("verdict-card");
  const verdictTitle = $("verdict-title");
  const verdictExtra = $("verdict-extra");
  const mTime = $("m-time");
  const mDistinct = $("m-distinct");
  const mGenerated = $("m-generated");
  const mDepth = $("m-depth");
  const traceView = $("trace-view");

  let worker = null;
  let wasmReady = false;
  let runSeq = 0;
  let lastResult = null;
  let activePresetId = presets[0]?.id || "";
  const lspHandlers = new Set();

  function fmtNum(n) {
    if (typeof n !== "number" || !Number.isFinite(n)) return "—";
    return n.toLocaleString("en-US");
  }

  function fmtMs(ms) {
    if (typeof ms !== "number" || !Number.isFinite(ms)) return "—";
    if (ms < 1) return `${ms.toFixed(2)} ms`;
    if (ms < 1000) return `${ms.toFixed(1)} ms`;
    return `${(ms / 1000).toFixed(2)} s`;
  }

  function updatePlusCalBadge(src) {
    pcalIndicator.hidden = !/--(?:fair\s+)?algorithm\b/.test(src || "");
  }

  function updateDiagStatus(el, diags) {
    if (!diags || diags.length === 0) {
      el.hidden = true;
      el.textContent = "";
      el.classList.remove("has-error");
      return;
    }
    let errs = 0;
    let warns = 0;
    for (const d of diags) {
      if ((d.severity ?? 1) === 1) errs += 1;
      else warns += 1;
    }
    const parts = [];
    if (errs > 0) parts.push(`${errs} ${errs === 1 ? "error" : "errors"}`);
    if (warns > 0) parts.push(`${warns} ${warns === 1 ? "warning" : "warnings"}`);
    el.textContent = parts.join(", ");
    el.classList.toggle("has-error", errs > 0);
    el.hidden = false;
  }

  const editor = window.TigerTlaEditor.createPlaygroundWorkspace({
    tlaParent: tlaHost,
    cfgParent: cfgHost,
    initialTla: presets[0]?.tla || "",
    initialCfg: presets[0]?.cfg || "",
    onTlaChange: (src) => updatePlusCalBadge(src),
    onCfgChange: () => {},
    onRunCheck: () => runModelCheck(),
    onDiagnostics: (uri, diags) => {
      if (uri.endsWith(".cfg")) updateDiagStatus(cfgDiagStatus, diags);
      else updateDiagStatus(specDiagStatus, diags);
    },
  });

  window.__tigerPlayground = { editor };

  // ---- Searchable Categorized Example Picker ----

  function renderPresetList(query) {
    presetList.textContent = "";
    const q = (query || "").trim().toLowerCase();
    const groups = new Map();
    for (const p of presets) {
      const hay = `${p.name} ${p.category || ""} ${p.note || ""} ${p.hint || ""} ${p.id}`.toLowerCase();
      if (q && !hay.includes(q)) continue;
      const cat = p.category || "Examples";
      if (!groups.has(cat)) groups.set(cat, []);
      groups.get(cat).push(p);
    }
    if (groups.size === 0) {
      const empty = document.createElement("div");
      empty.className = "preset-empty";
      empty.textContent = "No matching examples.";
      presetList.appendChild(empty);
      return;
    }
    for (const [cat, list] of groups.entries()) {
      const heading = document.createElement("div");
      heading.className = "preset-group-label";
      heading.textContent = cat;
      presetList.appendChild(heading);

      for (const p of list) {
        const item = document.createElement("button");
        item.type = "button";
        item.className = "preset-item" + (p.id === activePresetId ? " selected" : "");
        item.setAttribute("role", "option");
        item.setAttribute("aria-selected", p.id === activePresetId ? "true" : "false");
        item.dataset.presetId = p.id;

        const title = document.createElement("span");
        title.className = "preset-item-title";
        title.textContent = p.name;
        item.appendChild(title);

        if (p.note) {
          const sub = document.createElement("span");
          sub.className = "preset-item-sub";
          sub.textContent = p.note;
          item.appendChild(sub);
        }

        item.addEventListener("click", () => {
          closePresetMenu();
          window.history.replaceState(null, "", `#preset=${encodeURIComponent(p.id)}`);
          loadPreset(p.id, true);
        });
        presetList.appendChild(item);
      }
    }
  }

  function openPresetMenu() {
    presetMenu.hidden = false;
    presetTrigger.setAttribute("aria-expanded", "true");
    presetSearch.value = "";
    renderPresetList("");
    presetSearch.focus();
  }

  function closePresetMenu() {
    presetMenu.hidden = true;
    presetTrigger.setAttribute("aria-expanded", "false");
  }

  presetTrigger.addEventListener("click", () => {
    if (presetMenu.hidden) openPresetMenu();
    else closePresetMenu();
  });

  presetSearch.addEventListener("input", () => renderPresetList(presetSearch.value));

  presetSearch.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      ev.preventDefault();
      closePresetMenu();
      presetTrigger.focus();
    } else if (ev.key === "Enter") {
      const first = presetList.querySelector(".preset-item");
      if (first) {
        ev.preventDefault();
        first.click();
      }
    }
  });

  document.addEventListener("click", (ev) => {
    if (!presetMenu.hidden && !presetPicker.contains(ev.target)) {
      closePresetMenu();
    }
  });

  function setHint(hintText) {
    if (hintText && hintText.trim().length > 0) {
      presetHint.textContent = "";
      const label = document.createElement("strong");
      label.textContent = "Try fixing it: ";
      presetHint.appendChild(label);
      presetHint.appendChild(document.createTextNode(hintText));
      presetHint.hidden = false;
    } else {
      presetHint.textContent = "";
      presetHint.hidden = true;
    }
  }

  function loadPreset(id, shouldRun) {
    const p = presets.find((x) => x.id === id) || presets[0];
    if (!p) return;
    activePresetId = p.id;
    presetTriggerLabel.textContent = p.name;
    presetNote.textContent = p.note || "";
    setHint(p.hint || "");
    editor.setDocs(p.tla, p.cfg);
    optDeadlock.checked = p.deadlock;
    optSymbolic.checked = p.symbolic;
    optSymmetry.checked = p.symmetry;
    updatePlusCalBadge(p.tla);
    if (shouldRun && wasmReady) runModelCheck();
  }

  // ---- Trace & Verdict Rendering (preserves 871b3f0 invariants) ----

  function parseTrace(traceText) {
    const blocks = [];
    const lines = traceText.replace(/\r\n/g, "\n").split("\n");
    let current = null;
    for (const line of lines) {
      const m = line.match(/^(?:State\s+\d+:|Back to state\s+\d+:|\d+:\s*Stuttering|Stuttering)/);
      if (m) {
        current = { header: line.trim(), vars: [] };
        blocks.push(current);
      } else if (current) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        const vm = trimmed.match(/^\/\\\s*([A-Za-z0-9_]+)\s*=\s*(.*)$/);
        if (vm) {
          current.vars.push({ name: vm[1], value: vm[2], raw: trimmed });
        } else if (current.vars.length > 0) {
          current.vars[current.vars.length - 1].value += "\n" + trimmed;
          current.vars[current.vars.length - 1].raw += "\n" + trimmed;
        } else {
          current.vars.push({ name: "", value: trimmed, raw: trimmed });
        }
      }
    }
    return blocks;
  }

  function renderTrace(res) {
    traceView.textContent = "";
    if (!res) return;

    if (res.trace_text && res.trace_text.trim().length > 0) {
      const steps = parseTrace(res.trace_text);
      if (steps.length > 0 && steps.some((s) => s.vars.length > 0)) {
        const prevValues = new Map();
        const highlight = optDiffOnly.checked;

        for (let i = 0; i < steps.length; i++) {
          const step = steps[i];
          const box = document.createElement("div");
          box.className = "trace-step";

          const head = document.createElement("div");
          head.className = "step-head";
          head.textContent = step.header;
          box.appendChild(head);

          for (const v of step.vars) {
            const changed = i === 0 || !v.name || prevValues.get(v.name) !== v.value;
            if (v.name) prevValues.set(v.name, v.value);

            const line = document.createElement("div");
            line.className = "var-line " + (highlight ? (changed ? "changed" : "unchanged") : "");
            line.textContent = v.name ? `${v.name} = ${v.value}` : v.raw;
            box.appendChild(line);
          }
          traceView.appendChild(box);
        }
        return;
      }

      const pre = document.createElement("pre");
      pre.className = "raw-pre";
      pre.textContent = res.trace_text;
      traceView.appendChild(pre);
      return;
    }

    const pre = document.createElement("pre");
    pre.className = "raw-pre";
    if (res.status === "ok") {
      if (res.symbolic_proved) {
        pre.textContent = `Proved inductively (k = ${res.symbolic_k ?? 0}).`;
      } else {
        pre.textContent = `No errors in ${fmtNum(res.distinct)} distinct states.`;
      }
    } else {
      pre.textContent = res.message || "No details from the checker.";
    }
    traceView.appendChild(pre);
  }

  function renderResult(res) {
    lastResult = res;
    const ok = res.status === "ok";
    verdictCard.className = "verdict " + (ok ? "ok" : "fail");

    if (ok) {
      verdictTitle.textContent = res.symbolic_proved ? "Invariant proved inductively" : "No errors found";
    } else if (res.status === "invariant" || res.status === "invariant_violation" || res.exit_code === 12) {
      verdictTitle.textContent = res.violated_name
        ? `Invariant ${res.violated_name} violated`
        : "Invariant violated";
    } else if (res.status === "deadlock" || res.exit_code === 11) {
      verdictTitle.textContent = "Deadlock reached";
    } else if (res.status === "liveness_violation" || res.exit_code === 13) {
      verdictTitle.textContent = res.violated_name
        ? `Temporal property ${res.violated_name} violated`
        : "Liveness property violated";
    } else if (res.load_failed) {
      verdictTitle.textContent = "The checker failed to load";
    } else if (res.status === "parse_error") {
      verdictTitle.textContent = "Parse error";
    } else {
      verdictTitle.textContent = `Stopped with exit code ${res.exit_code}`;
    }

    mTime.textContent = res.elapsed_ms > 0 ? fmtMs(res.elapsed_ms) : "—";
    mDistinct.textContent = fmtNum(res.distinct);
    mGenerated.textContent = fmtNum(res.generated);
    mDepth.textContent = fmtNum(res.depth);

    const extras = [];
    if (res.translated_pluscal) extras.push("Translated from PlusCal");
    if (res.symbolic_active) extras.push(`Symbolic, k = ${res.symbolic_k}`);
    if (res.auto_sym_active) {
      extras.push(`Symmetry: ${res.auto_sym_blocks} group(s), ${res.auto_sym_elems} elements`);
    }
    if (extras.length > 0) {
      verdictExtra.hidden = false;
      verdictExtra.textContent = extras.join(" · ");
    } else {
      verdictExtra.hidden = true;
    }

    renderTrace(res);
  }

  function runModelCheck() {
    if (!wasmReady || !worker) return;
    runSeq += 1;
    btnRun.disabled = true;
    btnRun.textContent = "Checking…";
    engineStatus.textContent = "Checking…";

    worker.postMessage({
      type: "check",
      id: runSeq,
      tla: editor.getTla(),
      cfg: editor.getCfg(),
      deadlock: optDeadlock.checked,
      symbolic: optSymbolic.checked,
      symmetry: optSymmetry.checked,
    });
  }

  function encodeShareState() {
    const payload = JSON.stringify({
      tla: editor.getTla(),
      cfg: editor.getCfg(),
      d: optDeadlock.checked ? 1 : 0,
      s: optSymbolic.checked ? 1 : 0,
      y: optSymmetry.checked ? 1 : 0,
    });
    const bytes = new TextEncoder().encode(payload);
    let bin = "";
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  }

  function tryLoadFromHash() {
    const hash = window.location.hash.slice(1);
    if (!hash) return false;
    const params = new URLSearchParams(hash);
    if (params.has("preset")) {
      loadPreset(params.get("preset"), false);
      return true;
    }
    if (params.has("spec")) {
      try {
        const b64 = params.get("spec").replace(/-/g, "+").replace(/_/g, "/");
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const data = JSON.parse(new TextDecoder().decode(bytes));
        editor.setDocs(data.tla || "", data.cfg || "");
        optDeadlock.checked = data.d !== 0;
        optSymbolic.checked = data.s === 1;
        optSymmetry.checked = data.y === 1;
        presetTriggerLabel.textContent = "Shared spec";
        presetNote.textContent = "From a shared link";
        setHint("");
        updatePlusCalBadge(data.tla || "");
        return true;
      } catch (_) {
        return false;
      }
    }
    return false;
  }

  if (!tryLoadFromHash()) {
    loadPreset(presets[0]?.id, false);
  }

  optDiffOnly.addEventListener("change", () => renderTrace(lastResult));
  optDeadlock.addEventListener("change", runModelCheck);
  optSymbolic.addEventListener("change", runModelCheck);
  optSymmetry.addEventListener("change", runModelCheck);
  btnRun.addEventListener("click", runModelCheck);

  document.addEventListener("keydown", (ev) => {
    if ((ev.metaKey || ev.ctrlKey) && ev.key === "Enter") {
      ev.preventDefault();
      runModelCheck();
    }
  });

  btnShare.addEventListener("click", async () => {
    const encoded = encodeShareState();
    const url = `${window.location.origin}${window.location.pathname}#spec=${encoded}`;
    window.history.replaceState(null, "", `#spec=${encoded}`);
    try {
      await navigator.clipboard.writeText(url);
      btnShare.textContent = "Copied";
      setTimeout(() => (btnShare.textContent = "Copy link"), 1500);
    } catch (_) {
      btnShare.textContent = "Link is in the address bar";
      setTimeout(() => (btnShare.textContent = "Copy link"), 1500);
    }
  });

  btnCopyInstall.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(installCmd.textContent.trim());
      btnCopyInstall.textContent = "Copied";
      setTimeout(() => (btnCopyInstall.textContent = "Copy"), 1500);
    } catch (_) {}
  });

  worker = new Worker("worker.js");
  const lspTransport = {
    send(message) {
      worker.postMessage({ type: "lsp", payload: message });
    },
    subscribe(handler) {
      lspHandlers.add(handler);
    },
    unsubscribe(handler) {
      lspHandlers.delete(handler);
    },
  };

  worker.onerror = (ev) => {
    engineStatus.textContent = "Failed to load";
    btnRun.textContent = "Unavailable";
    renderResult({
      status: "runtime_error",
      exit_code: 1,
      message: ev.message || "",
      elapsed_ms: 0,
      load_failed: true,
    });
  };

  worker.onmessage = (ev) => {
    const msg = ev.data;
    if (msg.type === "lsp") {
      for (const h of lspHandlers) h(msg.payload);
    } else if (msg.type === "ready") {
      wasmReady = true;
      engineStatus.textContent = "";
      btnRun.disabled = false;
      btnRun.textContent = "Check";
      editor.connect(lspTransport);
      runModelCheck();
    } else if (msg.type === "result") {
      if (msg.id !== runSeq) return;
      btnRun.disabled = false;
      btnRun.textContent = "Check";
      engineStatus.textContent = msg.result.elapsed_ms > 0 ? `Took ${fmtMs(msg.result.elapsed_ms)}` : "";
      renderResult(msg.result);
    } else if (msg.type === "error") {
      engineStatus.textContent = "Failed to load";
      btnRun.textContent = "Unavailable";
      renderResult({
        status: "runtime_error",
        exit_code: 1,
        message: msg.message,
        elapsed_ms: 0,
        load_failed: true,
      });
    }
  };
})();
