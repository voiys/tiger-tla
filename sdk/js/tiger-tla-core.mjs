/**
 * Zero-dependency ES module client for `tiger-tla-core.wasm` (ABI v1, 0 host imports).
 *
 * Works in Node.js 20+, Bun, Deno, browsers, and Cloudflare Workers.
 * All linear-memory allocations are freed in `try/finally` blocks, and `memory.buffer`
 * views are always re-acquired after calls so `memory.grow()` never detaches buffers.
 */

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8");

export const RC_REJECTED = 1;
export const RC_OK = 0;
export const RC_INVALID = -1;
export const RC_OOM = -2;
export const RC_UNSUPPORTED = -3;
export const RC_BUSY = -4;

export class TigerTlaError extends Error {
  constructor(code, message) {
    super(message);
    this.name = "TigerTlaError";
    this.code = code;
  }
}

export class PrepareRejectedError extends TigerTlaError {
  constructor(diagnostic) {
    const msg = diagnostic?.message || "TLA+ workspace rejected during prepare";
    super(RC_REJECTED, msg);
    this.name = "PrepareRejectedError";
    this.diagnostic = diagnostic;
  }
}

function errorForCode(code, op) {
  switch (code) {
    case RC_INVALID:
      return new TigerTlaError(code, `${op}: invalid argument or malformed request`);
    case RC_OOM:
      return new TigerTlaError(code, `${op}: out of WebAssembly memory`);
    case RC_UNSUPPORTED:
      return new TigerTlaError(code, `${op}: unsupported option for wasm-core`);
    case RC_BUSY:
      return new TigerTlaError(code, `${op}: model or session is busy (exclusive lease active)`);
    default:
      return new TigerTlaError(code, `${op}: unexpected error code ${code}`);
  }
}

function allocBytes(exports, bytes) {
  if (bytes.length === 0) return { ptr: 0, len: 0 };
  const ptr = exports.wasm_alloc(bytes.length) >>> 0;
  if (ptr === 0) throw errorForCode(RC_OOM, "wasm_alloc");
  new Uint8Array(exports.memory.buffer, ptr, bytes.length).set(bytes);
  return { ptr, len: bytes.length };
}

function readAndFreeDesc(exports, descPtr) {
  const view = new Uint32Array(exports.memory.buffer, descPtr, 2);
  const outPtr = view[0];
  const outLen = view[1];
  if (outPtr === 0 || outLen === 0) return null;
  try {
    const slice = new Uint8Array(exports.memory.buffer, outPtr, outLen);
    return JSON.parse(decoder.decode(slice));
  } finally {
    exports.wasm_free(outPtr, outLen);
  }
}

const JIT_ENV_NAMES = [
  "jit_emit_cand_1",
  "jit_emit_cand_2",
  "jit_emit_cand_4",
  "jit_emit_cand_8",
  "jit_emit_cand_fast_1",
  "jit_emit_cand_fast_2",
  "jit_emit_cand_fast_4",
  "jit_emit_cand_fast_8",
  "jit_int_in_slice",
  "jit_lut_lookup",
  "jit_int_div_floor",
  "jit_int_mod",
  "jit_patch_bit_set_dyn",
  "jit_seq_index",
  "jit_fcn_index",
  "jit_seq_tail",
  "jit_seq_copy",
  "jit_seq_append",
  "jit_except_update",
  "jit_host_eval",
];

function buildJitEnv(exports) {
  if (
    typeof exports.wasm_model_jit_compile_v1 !== "function" ||
    typeof exports.wasm_model_attach_jit_v1 !== "function" ||
    !(exports.__indirect_function_table instanceof WebAssembly.Table)
  ) {
    return null;
  }
  const env = { memory: exports.memory };
  for (const name of JIT_ENV_NAMES) {
    if (typeof exports[name] !== "function") return null;
    env[name] = exports[name];
  }
  return env;
}

function canUseJit(opts = {}) {
  const maxBytes = opts.maxBytes ?? opts.max_bytes ?? 0;
  return !maxBytes;
}

function normalizeCheckOpts(opts = {}) {
  return {
    check_deadlock: opts.checkDeadlock ?? opts.check_deadlock ?? true,
    max_states: opts.maxStates ?? opts.max_states ?? 0,
    max_bytes: opts.maxBytes ?? opts.max_bytes ?? 0,
  };
}

function normalizeTraceOpts(opts = {}) {
  return {
    max_bytes: opts.maxBytes ?? opts.max_bytes ?? 0,
    max_hidden_steps: opts.maxHiddenSteps ?? opts.max_hidden_steps ?? 0,
    require_all_actions: opts.requireAllActions ?? opts.require_all_actions ?? false,
    require_all_fields: opts.requireAllFields ?? opts.require_all_fields ?? false,
    check_invariants: opts.checkInvariants ?? opts.check_invariants ?? true,
    check_constraints: opts.checkConstraints ?? opts.check_constraints ?? true,
  };
}

function normalizeObserveOpts(opts = {}) {
  const schema = opts.schema ?? opts.baseSchema ?? opts.base_schema ?? [];
  const loggable = opts.loggableFields ?? opts.loggable_fields ?? null;
  return {
    schema,
    loggable_fields: loggable,
    bad_traces: opts.badTraces ?? opts.bad_traces ?? [],
    bad_labels: opts.badLabels ?? opts.bad_labels ?? [],
    legal_traces: opts.legalTraces ?? opts.legal_traces ?? [],
    on_change: opts.onChange ?? opts.on_change ?? null,
    max_add: opts.maxAdd ?? opts.max_add ?? 3,
    keep_actions: opts.keepActions ?? opts.keep_actions ?? false,
    max_bytes: opts.maxBytes ?? opts.max_bytes ?? 0,
    max_hidden_steps: opts.maxHiddenSteps ?? opts.max_hidden_steps ?? 0,
    check_invariants: opts.checkInvariants ?? opts.check_invariants ?? true,
    check_constraints: opts.checkConstraints ?? opts.check_constraints ?? true,
  };
}

function normalizeWorkspace(ws) {
  return {
    root: { name: ws.root.name, source: ws.root.source },
    modules: (ws.modules ?? []).map((m) => ({ name: m.name, source: m.source })),
    config: ws.config ?? null,
  };
}

export class TraceSession {
  #exports;
  #handle;
  #release;
  #hasFastPush;
  #outPtr = 0;
  #inPtr = 0;
  #inCap = 0;
  #cachedBuf = null;
  #inView = null;
  #outView = null;

  constructor(exports, handle, release = null) {
    this.#release = release;
    this.#exports = exports;
    this.#handle = handle;
    this.#hasFastPush = typeof exports.wasm_session_push_fast_v1 === "function";
  }

  get closed() {
    return this.#handle === 0;
  }

  #requireOpen(op) {
    if (this.#handle === 0) {
      throw new TigerTlaError(RC_INVALID, `${op}: TraceSession is already closed`);
    }
    return this.#handle;
  }

  #refreshViews() {
    const buf = this.#exports.memory.buffer;
    if (buf !== this.#cachedBuf) {
      this.#cachedBuf = buf;
      this.#inView = this.#inPtr !== 0 ? new Uint8Array(buf, this.#inPtr, this.#inCap) : null;
      this.#outView = this.#outPtr !== 0 ? new Uint32Array(buf, this.#outPtr, 5) : null;
    }
  }

  #ensureFastBuffers(minInCap) {
    if (this.#outPtr === 0) {
      const p = this.#exports.wasm_alloc(20) >>> 0;
      if (p === 0) throw errorForCode(RC_OOM, "TraceSession.push");
      this.#outPtr = p;
      this.#cachedBuf = null;
    }
    if (this.#inCap < minInCap) {
      let nextCap = Math.max(4096, this.#inCap || 4096);
      while (nextCap < minInCap) nextCap *= 2;
      const nextPtr = this.#exports.wasm_alloc(nextCap) >>> 0;
      if (nextPtr === 0) throw errorForCode(RC_OOM, "TraceSession.push");
      if (this.#inPtr !== 0) this.#exports.wasm_free(this.#inPtr, this.#inCap);
      this.#inPtr = nextPtr;
      this.#inCap = nextCap;
      this.#cachedBuf = null;
    }
    this.#refreshViews();
  }

  #writeObsToInBuf(text) {
    const n = text.length;
    if (this.#outPtr === 0 || this.#inCap < n) {
      this.#ensureFastBuffers(Math.max(4096, n));
    } else {
      this.#refreshViews();
    }
    const dst = this.#inView;
    for (let i = 0; i < n; i++) {
      const c = text.charCodeAt(i);
      if (c >= 0x80) {
        const maxBytes = n * 3;
        if (this.#inCap < maxBytes) this.#ensureFastBuffers(maxBytes);
        return encoder.encodeInto(text, this.#inView).written;
      }
      dst[i] = c;
    }
    return n;
  }

  #pushFast(handle, text) {
    const written = this.#writeObsToInBuf(text);
    const rc = this.#exports.wasm_session_push_fast_v1(handle, this.#inPtr, written, this.#outPtr);
    if (rc !== RC_OK) throw errorForCode(rc, "TraceSession.push");
    this.#refreshViews();
    const out = this.#outView;
    if (out[0] === 0) {
      return {
        schema_version: 1,
        kind: "step",
        status: "ok",
        exit_code: 0,
        step: out[1],
        candidates: out[2],
        hidden_steps_used: out[3],
        stutter_count: out[4],
        diverged_line: 0,
        message: null,
        violated_invariant: null,
        matched_prefix: null,
        diffs: [],
        candidate_actions: [],
      };
    }
    const jsonPtr = out[1];
    const jsonLen = out[2];
    if (jsonPtr === 0 || jsonLen === 0) return null;
    try {
      const slice = new Uint8Array(this.#exports.memory.buffer, jsonPtr, jsonLen);
      return JSON.parse(decoder.decode(slice));
    } finally {
      this.#exports.wasm_free(jsonPtr, jsonLen);
    }
  }

  push(obs) {
    const handle = this.#requireOpen("TraceSession.push");
    const text = typeof obs === "string" ? obs : JSON.stringify(obs);
    if (this.#hasFastPush) return this.#pushFast(handle, text);
    const bytes = encoder.encode(text);
    const req = allocBytes(this.#exports, bytes);
    const descPtr = this.#exports.wasm_alloc(8) >>> 0;
    if (descPtr === 0) {
      if (req.ptr) this.#exports.wasm_free(req.ptr, req.len);
      throw errorForCode(RC_OOM, "TraceSession.push");
    }
    try {
      const rc = this.#exports.wasm_session_push_v1(handle, req.ptr, req.len, descPtr);
      if (rc !== RC_OK) throw errorForCode(rc, "TraceSession.push");
      return readAndFreeDesc(this.#exports, descPtr);
    } finally {
      if (req.ptr) this.#exports.wasm_free(req.ptr, req.len);
      this.#exports.wasm_free(descPtr, 8);
    }
  }

  finish() {
    const handle = this.#requireOpen("TraceSession.finish");
    const descPtr = this.#exports.wasm_alloc(8) >>> 0;
    if (descPtr === 0) throw errorForCode(RC_OOM, "TraceSession.finish");
    try {
      const rc = this.#exports.wasm_session_finish_v1(handle, descPtr);
      if (rc !== RC_OK) throw errorForCode(rc, "TraceSession.finish");
      return readAndFreeDesc(this.#exports, descPtr);
    } finally {
      this.#exports.wasm_free(descPtr, 8);
    }
  }

  reset() {
    const handle = this.#requireOpen("TraceSession.reset");
    const rc = this.#exports.wasm_session_reset_v1(handle);
    if (rc !== RC_OK) throw errorForCode(rc, "TraceSession.reset");
  }

  close() {
    if (this.#handle !== 0) {
      this.#exports.wasm_session_free_v1(this.#handle);
      this.#handle = 0;
      if (this.#inPtr !== 0) {
        this.#exports.wasm_free(this.#inPtr, this.#inCap);
        this.#inPtr = 0;
        this.#inCap = 0;
      }
      if (this.#outPtr !== 0) {
        this.#exports.wasm_free(this.#outPtr, 20);
        this.#outPtr = 0;
      }
      this.#cachedBuf = null;
      this.#inView = null;
      this.#outView = null;
      this.#release?.();
      this.#release = null;
    }
  }

  [Symbol.dispose]() {
    this.close();
  }
}

export class Model {
  #exports;
  #handle;
  #tla;
  #session = null;
  #jitSlots = null;
  #jitInst = null;
  #jitDoneFor = undefined;
  #jitSyncBlocked = false;

  constructor(exports, handle, tla = null) {
    this.#exports = exports;
    this.#handle = handle;
    this.#tla = tla;
  }

  get closed() {
    return this.#handle === 0;
  }

  #requireOpen(op) {
    if (this.#handle === 0) {
      throw new TigerTlaError(RC_INVALID, `${op}: Model is already closed`);
    }
    return this.#handle;
  }

  #run(payload, op) {
    const handle = this.#requireOpen(op);
    const bytes = encoder.encode(JSON.stringify(payload));
    const req = allocBytes(this.#exports, bytes);
    const descPtr = this.#exports.wasm_alloc(8) >>> 0;
    if (descPtr === 0) {
      if (req.ptr) this.#exports.wasm_free(req.ptr, req.len);
      throw errorForCode(RC_OOM, op);
    }
    try {
      const rc = this.#exports.wasm_model_run_v1(handle, req.ptr, req.len, descPtr);
      if (rc !== RC_OK) throw errorForCode(rc, op);
      return readAndFreeDesc(this.#exports, descPtr);
    } finally {
      if (req.ptr) this.#exports.wasm_free(req.ptr, req.len);
      this.#exports.wasm_free(descPtr, 8);
    }
  }

  #releaseJitSlots() {
    if (this.#jitSlots && this.#tla) {
      this.#tla._releaseSlots(this.#jitSlots);
    }
    this.#jitSlots = null;
    this.#jitInst = null;
  }

  #compileJitBytes(want) {
    const exports = this.#exports;
    const outPtr = exports.wasm_alloc(8) >>> 0;
    if (outPtr === 0) return { status: "declined" };
    try {
      const ptr =
        exports.wasm_model_jit_compile_v1(this.#handle, want ? 1 : 0, outPtr, outPtr + 4) >>> 0;
      const view = new Uint32Array(exports.memory.buffer, outPtr, 2);
      const len = view[0] >>> 0;
      const nFns = view[1] >>> 0;
      if (ptr === 0 && nFns === 0xffffffff) return { status: "busy" };
      if (this.#jitSlots !== null) this.#releaseJitSlots();
      if (ptr === 0 || len === 0 || nFns === 0) return { status: "declined" };
      return {
        status: "ok",
        bytes: new Uint8Array(exports.memory.buffer, ptr, len).slice(),
        nFns,
      };
    } finally {
      exports.wasm_free(outPtr, 8);
    }
  }

  #attachJitInstance(inst, nFns) {
    if (this.#handle === 0) return false;
    const exports = this.#exports;
    const slots = this.#tla._allocSlots(nFns);
    let attached = false;
    try {
      const table = exports.__indirect_function_table;
      for (let i = 0; i < nFns; i++) {
        table.set(slots[i], inst.exports[`f${i}`]);
      }
      const buf = exports.wasm_alloc(nFns * 4) >>> 0;
      if (buf === 0) return false;
      try {
        new Uint32Array(exports.memory.buffer, buf, nFns).set(slots);
        attached = exports.wasm_model_attach_jit_v1(this.#handle, buf, nFns) === 1;
      } finally {
        exports.wasm_free(buf, nFns * 4);
      }
    } finally {
      if (!attached) this.#tla._releaseSlots(slots);
    }
    if (attached) {
      if (this.#jitSlots !== null) this.#releaseJitSlots();
      this.#jitSlots = slots;
      this.#jitInst = inst;
      this.#jitSyncBlocked = false;
    }
    return attached;
  }

  #ensureJit(checkDeadlock) {
    const want = Boolean(checkDeadlock);
    if (!this.#tla?._jitEnv || this.#jitDoneFor === want) return;
    const compiled = this.#compileJitBytes(want);
    if (compiled.status === "busy") return;
    if (compiled.status !== "ok") {
      this.#jitDoneFor = want;
      this.#jitSyncBlocked = false;
      return;
    }
    try {
      const mod = new WebAssembly.Module(compiled.bytes);
      const inst = new WebAssembly.Instance(mod, { env: this.#tla._jitEnv });
      this.#attachJitInstance(inst, compiled.nFns);
    } catch {
      // Dynamic sync WASM compile blocked (e.g. browser >4 KiB main-thread cap or CSP):
      // mark sync-blocked so `ensureJitAsync()` / `checkAsync()` can still compile asynchronously.
      this.#jitSyncBlocked = true;
    }
    this.#jitDoneFor = want;
  }

  /**
   * Asynchronously compiles and attaches the model's dynamic WASM-JIT module via
   * `WebAssembly.compile` + `WebAssembly.instantiate`, avoiding browser main-thread
   * >4 KiB synchronous `WebAssembly.Module` caps.
   */
  async ensureJitAsync(options = {}) {
    const norm = normalizeCheckOpts(options);
    const want = Boolean(norm.check_deadlock);
    this.#requireOpen("Model.ensureJitAsync");
    if (!this.#tla?._jitEnv) return false;
    if (this.#jitDoneFor === want && !this.#jitSyncBlocked) return this.#jitInst !== null;
    const compiled = this.#compileJitBytes(want);
    if (compiled.status === "busy") return false;
    if (compiled.status !== "ok") {
      this.#jitDoneFor = want;
      this.#jitSyncBlocked = false;
      return false;
    }
    try {
      const mod = await WebAssembly.compile(compiled.bytes);
      if (this.#handle === 0) return false;
      const inst = await WebAssembly.instantiate(mod, { env: this.#tla._jitEnv });
      if (this.#handle === 0) return false;
      const ok = this.#attachJitInstance(inst, compiled.nFns);
      if (ok) this.#jitDoneFor = want;
      return ok;
    } catch {
      this.#jitDoneFor = want;
      this.#jitSyncBlocked = false;
      return false;
    }
  }

  check(options = {}) {
    const norm = normalizeCheckOpts(options);
    if (canUseJit(options)) {
      this.#requireOpen("Model.check");
      this.#ensureJit(norm.check_deadlock);
    }
    return this.#run({ version: 1, op: "check", ...norm }, "Model.check");
  }

  async checkAsync(options = {}) {
    const norm = normalizeCheckOpts(options);
    if (canUseJit(options)) {
      this.#requireOpen("Model.checkAsync");
      await this.ensureJitAsync({ checkDeadlock: norm.check_deadlock });
    }
    return this.#run({ version: 1, op: "check", ...norm }, "Model.checkAsync");
  }

  metadata() {
    return this.#run({ version: 1, op: "metadata" }, "Model.metadata");
  }

  validateTrace(ndjson, options = {}) {
    return this.#run(
      { version: 1, op: "trace", ndjson, ...normalizeTraceOpts(options) },
      "Model.validateTrace",
    );
  }

  observe(options = {}) {
    return this.#run(
      { version: 1, op: "observe", ...normalizeObserveOpts(options) },
      "Model.observe",
    );
  }

  startTraceSession(options = null) {
    const handle = this.#requireOpen("Model.startTraceSession");
    if (this.#session) throw errorForCode(RC_BUSY, "Model.startTraceSession");
    const outPtr = this.#exports.wasm_alloc(4) >>> 0;
    if (outPtr === 0) throw errorForCode(RC_OOM, "Model.startTraceSession");
    let req = { ptr: 0, len: 0 };
    try {
      if (options != null) {
        const bytes = encoder.encode(JSON.stringify({ version: 1, ...normalizeTraceOpts(options) }));
        req = allocBytes(this.#exports, bytes);
      }
      const rc = this.#exports.wasm_session_create_v1(handle, req.ptr, req.len, outPtr);
      if (rc !== RC_OK) throw errorForCode(rc, "Model.startTraceSession");
      const sessHandle = new Uint32Array(this.#exports.memory.buffer, outPtr, 1)[0];
      this.#session = new TraceSession(this.#exports, sessHandle, () => {
        this.#session = null;
      });
      return this.#session;
    } finally {
      if (req.ptr) this.#exports.wasm_free(req.ptr, req.len);
      this.#exports.wasm_free(outPtr, 4);
    }
  }

  close() {
    if (this.#handle !== 0) {
      if (this.#session) throw errorForCode(RC_BUSY, "Model.close");
      // Older ABI v1 modules returned void on successful teardown.
      const rc = this.#exports.wasm_model_free_v1(this.#handle) ?? RC_OK;
      if (rc !== RC_OK) throw errorForCode(rc, "Model.close");
      this.#handle = 0;
      this.#releaseJitSlots();
    }
  }

  [Symbol.dispose]() {
    this.close();
  }
}

export class TigerTla {
  #exports;

  constructor(instance) {
    const exports = instance.exports;
    if (typeof exports.wasm_abi_version !== "function" || exports.wasm_abi_version() !== 1) {
      throw new TigerTlaError(RC_UNSUPPORTED, "Expected tiger-tla-core.wasm ABI v1");
    }
    this.#exports = exports;
    this._jitEnv = buildJitEnv(exports);
    this._freeSlots = [];
  }

  _allocSlots(count) {
    const table = this.#exports.__indirect_function_table;
    const slots = [];
    while (slots.length < count && this._freeSlots.length > 0) {
      slots.push(this._freeSlots.pop());
    }
    const rem = count - slots.length;
    if (rem > 0) {
      let base;
      try {
        base = table.grow(rem);
      } catch (err) {
        while (slots.length > 0) this._freeSlots.push(slots.pop());
        throw err;
      }
      for (let i = 0; i < rem; i++) slots.push(base + i);
    }
    return slots;
  }

  _releaseSlots(slots) {
    const table = this.#exports.__indirect_function_table;
    for (const slot of slots) {
      table.set(slot, null);
      this._freeSlots.push(slot);
    }
  }

  get abiVersion() {
    return this.#exports.wasm_abi_version();
  }

  #runOneShot(payload, op) {
    const bytes = encoder.encode(JSON.stringify(payload));
    const req = allocBytes(this.#exports, bytes);
    const descPtr = this.#exports.wasm_alloc(8) >>> 0;
    if (descPtr === 0) {
      if (req.ptr) this.#exports.wasm_free(req.ptr, req.len);
      throw errorForCode(RC_OOM, op);
    }
    try {
      const rc = this.#exports.wasm_run_v1(req.ptr, req.len, descPtr);
      if (rc !== RC_OK) throw errorForCode(rc, op);
      return readAndFreeDesc(this.#exports, descPtr);
    } finally {
      if (req.ptr) this.#exports.wasm_free(req.ptr, req.len);
      this.#exports.wasm_free(descPtr, 8);
    }
  }

  check(workspace, options = {}) {
    if (this._jitEnv && canUseJit(options)) {
      const prep = this.tryPrepare(workspace);
      if (prep.ok) {
        try {
          return prep.model.check(options);
        } finally {
          prep.model.close();
        }
      }
    }
    return this.#runOneShot(
      { version: 1, op: "check", ...normalizeWorkspace(workspace), ...normalizeCheckOpts(options) },
      "TigerTla.check",
    );
  }

  async checkAsync(workspace, options = {}) {
    if (this._jitEnv && canUseJit(options)) {
      const prep = this.tryPrepare(workspace);
      if (prep.ok) {
        try {
          return await prep.model.checkAsync(options);
        } finally {
          prep.model.close();
        }
      }
    }
    return this.#runOneShot(
      { version: 1, op: "check", ...normalizeWorkspace(workspace), ...normalizeCheckOpts(options) },
      "TigerTla.checkAsync",
    );
  }

  metadata(workspace) {
    return this.#runOneShot(
      { version: 1, op: "metadata", ...normalizeWorkspace(workspace) },
      "TigerTla.metadata",
    );
  }

  validateTrace(workspace, ndjson, options = {}) {
    return this.#runOneShot(
      {
        version: 1,
        op: "trace",
        ...normalizeWorkspace(workspace),
        ndjson,
        ...normalizeTraceOpts(options),
      },
      "TigerTla.validateTrace",
    );
  }

  observe(workspace, options = {}) {
    return this.#runOneShot(
      {
        version: 1,
        op: "observe",
        ...normalizeWorkspace(workspace),
        ...normalizeObserveOpts(options),
      },
      "TigerTla.observe",
    );
  }

  tryPrepare(workspace) {
    const bytes = encoder.encode(JSON.stringify({ version: 1, ...normalizeWorkspace(workspace) }));
    const req = allocBytes(this.#exports, bytes);
    const handlePtr = this.#exports.wasm_alloc(4) >>> 0;
    const descPtr = this.#exports.wasm_alloc(8) >>> 0;
    if (handlePtr === 0 || descPtr === 0) {
      if (req.ptr) this.#exports.wasm_free(req.ptr, req.len);
      if (handlePtr) this.#exports.wasm_free(handlePtr, 4);
      if (descPtr) this.#exports.wasm_free(descPtr, 8);
      throw errorForCode(RC_OOM, "TigerTla.prepare");
    }
    try {
      const rc = this.#exports.wasm_prepare_v1(req.ptr, req.len, handlePtr, descPtr);
      if (rc === RC_OK) {
        const handle = new Uint32Array(this.#exports.memory.buffer, handlePtr, 1)[0];
        return { ok: true, model: new Model(this.#exports, handle, this) };
      }
      if (rc === RC_REJECTED) {
        return { ok: false, diagnostic: readAndFreeDesc(this.#exports, descPtr) };
      }
      throw errorForCode(rc, "TigerTla.prepare");
    } finally {
      if (req.ptr) this.#exports.wasm_free(req.ptr, req.len);
      this.#exports.wasm_free(handlePtr, 4);
      this.#exports.wasm_free(descPtr, 8);
    }
  }

  prepare(workspace) {
    const res = this.tryPrepare(workspace);
    if (!res.ok) throw new PrepareRejectedError(res.diagnostic);
    return res.model;
  }
}

async function readDefaultWasmBytes() {
  const url = new URL("./tiger-tla-core.wasm", import.meta.url);
  if (url.protocol === "file:") {
    const { readFile } = await import("node:fs/promises");
    return readFile(url);
  }
  return fetch(url);
}

/**
 * Loads `tiger-tla-core.wasm` (0 host imports required).
 * When `source` is omitted, loads the bundled `./tiger-tla-core.wasm` next to this module.
 * Also accepts a `WebAssembly.Module`, `BufferSource` (`Uint8Array` / `ArrayBuffer`),
 * `URL`, or fetch `Response`.
 */
export async function loadTigerTla(source) {
  let resolved = source;
  if (resolved === undefined) {
    resolved = await readDefaultWasmBytes();
  } else if (resolved instanceof URL) {
    if (resolved.protocol === "file:") {
      const { readFile } = await import("node:fs/promises");
      resolved = await readFile(resolved);
    } else {
      resolved = await fetch(resolved);
    }
  }
  let instance;
  if (resolved instanceof WebAssembly.Module) {
    instance = await WebAssembly.instantiate(resolved, {});
  } else if (typeof Response !== "undefined" && resolved instanceof Response) {
    if (typeof WebAssembly.instantiateStreaming === "function") {
      try {
        ({ instance } = await WebAssembly.instantiateStreaming(resolved.clone(), {}));
      } catch {
        const bytes = await resolved.arrayBuffer();
        ({ instance } = await WebAssembly.instantiate(bytes, {}));
      }
    } else {
      const bytes = await resolved.arrayBuffer();
      ({ instance } = await WebAssembly.instantiate(bytes, {}));
    }
  } else {
    ({ instance } = await WebAssembly.instantiate(resolved, {}));
  }
  return new TigerTla(instance);
}
