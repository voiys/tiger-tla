(() => {
  const presets = window.TIGER_TLA_PRESETS || [];
  const $ = (id) => document.getElementById(id);

  const presetSelect = $("preset-select");
  const presetNote = $("preset-note");
  const tlaEditor = $("tla-editor");
  const cfgEditor = $("cfg-editor");
  const pcalIndicator = $("pcal-indicator");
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
  const verdictBadge = $("verdict-badge");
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

  function updatePlusCalBadge() {
    pcalIndicator.hidden = !/--(?:fair\s+)?algorithm\b/.test(tlaEditor.value);
  }

  function loadPreset(id, shouldRun) {
    const p = presets.find((x) => x.id === id) || presets[0];
    if (!p) return;
    presetSelect.value = p.id;
    presetNote.textContent = p.note;
    tlaEditor.value = p.tla;
    cfgEditor.value = p.cfg;
    optDeadlock.checked = p.deadlock;
    optSymbolic.checked = p.symbolic;
    optSymmetry.checked = p.symmetry;
    updatePlusCalBadge();
    if (shouldRun && wasmReady) runModelCheck();
  }

  function parseTrace(traceText) {
    const blocks = [];
    const lines = traceText.replace(/\r\n/g, "\n").split("\n");
    let current = null;
    for (const line of lines) {
      const m = line.match(/^State\s+(\d+):(.*)$/);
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
        pre.textContent = `Inductively proved across the full state space (k = ${res.symbolic_k ?? 0}). No counterexample exists.`;
      } else {
        pre.textContent = `No violations found across ${fmtNum(res.distinct)} distinct states (${fmtNum(res.generated)} generated, depth ${fmtNum(res.depth)}).`;
      }
    } else {
      pre.textContent = res.message || `Checker finished with status: ${res.status} (exit code ${res.exit_code}).`;
    }
    traceView.appendChild(pre);
  }

  function renderResult(res) {
    lastResult = res;
    const ok = res.status === "ok";
    verdictCard.className = "verdict " + (ok ? "ok" : "fail");

    if (ok) {
      verdictBadge.textContent = res.symbolic_proved ? "PROVED" : "PASS";
      verdictTitle.textContent = res.symbolic_proved
        ? "Invariant inductively proved (symbolic)"
        : "Model checking completed — no errors found";
    } else if (res.status === "invariant" || res.status === "invariant_violation" || res.exit_code === 12) {
      verdictBadge.textContent = "COUNTEREXAMPLE";
      verdictTitle.textContent = res.violated_name
        ? `Invariant ${res.violated_name} violated`
        : "Invariant violated";
    } else if (res.status === "deadlock" || res.exit_code === 11) {
      verdictBadge.textContent = "DEADLOCK";
      verdictTitle.textContent = "Deadlock reached";
    } else if (res.status === "liveness_violation" || res.exit_code === 13) {
      verdictBadge.textContent = "LIVENESS";
      verdictTitle.textContent = res.violated_name
        ? `Temporal property ${res.violated_name} violated`
        : "Liveness property violated";
    } else {
      verdictBadge.textContent = (res.status || "ERROR").toUpperCase().replace(/_/g, " ");
      verdictTitle.textContent = res.message || `Exited with code ${res.exit_code}`;
    }

    mTime.textContent = fmtMs(res.elapsed_ms);
    mDistinct.textContent = fmtNum(res.distinct);
    mGenerated.textContent = fmtNum(res.generated);
    mDepth.textContent = fmtNum(res.depth);

    const extras = [];
    if (res.translated_pluscal) extras.push("PlusCal translated in WASM");
    if (res.symbolic_active) {
      extras.push(res.symbolic_proved ? `Symbolic proof (k=${res.symbolic_k})` : `Symbolic active (k=${res.symbolic_k})`);
    }
    if (res.auto_sym_active) {
      extras.push(`Auto-symmetry active (${res.auto_sym_blocks} group, ${res.auto_sym_elems} elems)`);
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
    engineStatus.textContent = "Running in WASM worker…";

    worker.postMessage({
      type: "check",
      id: runSeq,
      tla: tlaEditor.value,
      cfg: cfgEditor.value,
      deadlock: optDeadlock.checked,
      symbolic: optSymbolic.checked,
      symmetry: optSymmetry.checked
    });
  }

  function encodeShareState() {
    const payload = JSON.stringify({
      tla: tlaEditor.value,
      cfg: cfgEditor.value,
      d: optDeadlock.checked ? 1 : 0,
      s: optSymbolic.checked ? 1 : 0,
      y: optSymmetry.checked ? 1 : 0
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
        tlaEditor.value = data.tla || "";
        cfgEditor.value = data.cfg || "";
        optDeadlock.checked = data.d !== 0;
        optSymbolic.checked = data.s === 1;
        optSymmetry.checked = data.y === 1;
        presetNote.textContent = "Loaded from shared URL";
        updatePlusCalBadge();
        return true;
      } catch (_) {
        return false;
      }
    }
    return false;
  }

  for (const p of presets) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = p.name;
    presetSelect.appendChild(opt);
  }

  if (!tryLoadFromHash()) {
    loadPreset(presets[0]?.id, false);
  }

  presetSelect.addEventListener("change", () => {
    window.history.replaceState(null, "", `#preset=${encodeURIComponent(presetSelect.value)}`);
    loadPreset(presetSelect.value, true);
  });

  tlaEditor.addEventListener("input", updatePlusCalBadge);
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
      btnShare.textContent = "Copied!";
      setTimeout(() => (btnShare.textContent = "Share link"), 1500);
    } catch (_) {
      btnShare.textContent = "URL updated";
      setTimeout(() => (btnShare.textContent = "Share link"), 1500);
    }
  });

  btnCopyInstall.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(installCmd.textContent.trim());
      btnCopyInstall.textContent = "Copied!";
      setTimeout(() => (btnCopyInstall.textContent = "Copy"), 1500);
    } catch (_) {}
  });

  worker = new Worker("worker.js");
  worker.onerror = (ev) => {
    engineStatus.textContent = "Worker error";
    btnRun.textContent = "Unavailable";
    renderResult({
      status: "runtime_error",
      exit_code: 1,
      message: ev.message || "Failed to initialize WebAssembly worker.",
      elapsed_ms: 0
    });
  };
  worker.onmessage = (ev) => {
    const msg = ev.data;
    if (msg.type === "ready") {
      wasmReady = true;
      const mb = (msg.bytes / (1024 * 1024)).toFixed(2);
      engineStatus.textContent = `WASM ready (${mb} MB, 0 imports)`;
      btnRun.disabled = false;
      btnRun.textContent = "Check Spec";
      runModelCheck();
    } else if (msg.type === "result") {
      if (msg.id !== runSeq) return;
      btnRun.disabled = false;
      btnRun.textContent = "Check Spec";
      engineStatus.textContent = `Checked in ${fmtMs(msg.result.elapsed_ms)}`;
      renderResult(msg.result);
    } else if (msg.type === "error") {
      engineStatus.textContent = "WASM failed to load";
      btnRun.textContent = "Unavailable";
      renderResult({ status: "runtime_error", exit_code: 1, message: msg.message, elapsed_ms: 0 });
    }
  };
})();
