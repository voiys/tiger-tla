// Zero-import WebAssembly worker for tiger-tla.wasm (model checker + LSP 3.17).
const encoder = new TextEncoder();
const decoder = new TextDecoder();

const FLAG_NO_DEADLOCK = 4;
const FLAG_SYMBOLIC = 8;
const FLAG_AUTO_SYMMETRY = 16;
const FLAG_GRAPH = 32;

let wasm = null;
const pendingLsp = [];

async function initWasm() {
  const response = await fetch("tiger-tla.wasm");
  if (!response.ok) {
    throw new Error(`Failed to fetch tiger-tla.wasm (HTTP ${response.status})`);
  }
  const bytes = await response.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  wasm = instance.exports;
  while (pendingLsp.length > 0) {
    handleLsp(pendingLsp.shift());
  }
  self.postMessage({ type: "ready", bytes: bytes.byteLength });
}

function allocBytes(bytes) {
  if (bytes.length === 0) return 0;
  const ptr = wasm.wasm_alloc(bytes.length);
  if (!ptr) throw new Error(`wasm_alloc(${bytes.length}) failed`);
  new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
  return ptr;
}

function readAndFree(ptr, len) {
  if (!ptr || !len) return "";
  const copy = new Uint8Array(wasm.memory.buffer, ptr, len).slice();
  wasm.wasm_free(ptr, len);
  return decoder.decode(copy);
}

function hasPlusCal(src) {
  return /--(?:fair\s+)?algorithm\b/.test(src);
}

function handleLsp(payload) {
  if (!wasm || !wasm.wasm_lsp_handle) return;
  const reqBytes = encoder.encode(payload);
  const reqPtr = allocBytes(reqBytes);
  let outText = "";
  try {
    const outPtr = wasm.wasm_lsp_handle(reqPtr, reqBytes.length);
    const outLen = wasm.wasm_result_len();
    outText = readAndFree(outPtr, outLen);
  } finally {
    if (reqPtr) wasm.wasm_free(reqPtr, reqBytes.length);
  }
  if (!outText) return;
  const list = JSON.parse(outText);
  if (Array.isArray(list)) {
    for (const item of list) {
      self.postMessage({ type: "lsp", payload: JSON.stringify(item) });
    }
  } else if (list && typeof list === "object") {
    self.postMessage({ type: "lsp", payload: JSON.stringify(list) });
  }
}

function runCheck(msg) {
  const t0 = performance.now();
  let tlaSrc = msg.tla || "";
  let translatedPlusCal = false;

  if (hasPlusCal(tlaSrc)) {
    const srcBytes = encoder.encode(tlaSrc);
    const srcPtr = allocBytes(srcBytes);
    try {
      const outPtr = wasm.wasm_pcal_translate(srcPtr, srcBytes.length);
      const outLen = wasm.wasm_result_len();
      const outText = readAndFree(outPtr, outLen);
      if (!outText) {
        return {
          status: "parse_error",
          exit_code: 150,
          message: "PlusCal translation returned empty output",
          elapsed_ms: performance.now() - t0
        };
      }
      if (outText.startsWith("{")) {
        const errObj = JSON.parse(outText);
        errObj.elapsed_ms = performance.now() - t0;
        return errObj;
      }
      tlaSrc = outText;
      translatedPlusCal = true;
    } finally {
      if (srcPtr) wasm.wasm_free(srcPtr, srcBytes.length);
    }
  }

  const tlaBytes = encoder.encode(tlaSrc);
  const cfgBytes = encoder.encode(msg.cfg || "");
  const tlaPtr = allocBytes(tlaBytes);
  const cfgPtr = allocBytes(cfgBytes);
  try {
    let flags = 0; // auto tier
    if (!msg.deadlock) flags |= FLAG_NO_DEADLOCK;
    if (msg.symbolic) flags |= FLAG_SYMBOLIC;
    if (msg.symmetry) flags |= FLAG_AUTO_SYMMETRY;
    if (msg.graph !== false) flags |= FLAG_GRAPH;

    const resPtr = wasm.wasm_check(tlaPtr, tlaBytes.length, cfgPtr, cfgBytes.length, flags);
    const resLen = wasm.wasm_result_len();
    const resText = readAndFree(resPtr, resLen);
    if (!resText) {
      return {
        status: "runtime_error",
        exit_code: 1,
        message: "WASM engine returned empty result",
        elapsed_ms: performance.now() - t0
      };
    }
    const parsed = JSON.parse(resText);
    parsed.elapsed_ms = performance.now() - t0;
    parsed.translated_pluscal = translatedPlusCal;
    return parsed;
  } finally {
    if (tlaPtr) wasm.wasm_free(tlaPtr, tlaBytes.length);
    if (cfgPtr) wasm.wasm_free(cfgPtr, cfgBytes.length);
  }
}

self.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === "lsp") {
    if (!wasm) {
      pendingLsp.push(msg.payload);
      return;
    }
    try {
      handleLsp(msg.payload);
    } catch (err) {
      console.error("tiger-tla lsp:", err);
    }
  } else if (msg.type === "lsp_reset") {
    if (wasm && wasm.wasm_lsp_reset) wasm.wasm_lsp_reset();
  } else if (msg.type === "check") {
    try {
      const result = runCheck(msg);
      self.postMessage({ type: "result", id: msg.id, result });
    } catch (err) {
      self.postMessage({
        type: "result",
        id: msg.id,
        result: {
          status: "runtime_error",
          exit_code: 1,
          message: String(err && err.message ? err.message : err),
          elapsed_ms: 0
        }
      });
    }
  }
};

initWasm().catch((err) => {
  self.postMessage({ type: "error", message: String(err && err.message ? err.message : err) });
});
