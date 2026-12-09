import { defineDoc, md, table } from "../support.ts";

export const wasmApi = defineDoc({
  quadrant: "reference",
  slug: "wasm-api",
  title: "WASM API reference",
  description:
    "The exports of tiger-tla.wasm: the buffer ABI, wasm_check flags and result JSON, wasm_pcal_translate, wasm_lsp_handle, and how results differ from CLI -json.",
  directAnswer:
    "`tiger-tla.wasm` is the checker compiled for `wasm32-freestanding`. It has zero imports and eight exports: `memory`, `wasm_alloc`, `wasm_free`, `wasm_result_len`, `wasm_check`, `wasm_pcal_translate`, `wasm_lsp_handle` and `wasm_lsp_reset`. Inputs and results are UTF-8 byte buffers in linear memory, and `wasm_check` returns a JSON object that is not the CLI `-json` object.",
  keywords: ["wasm", "webassembly", "wasm_check", "wasm_alloc", "browser", "worker", "playground", "json", "graph", "zero imports"],
  order: 4,
  relatedPaths: ["/docs/reference/cli", "/docs/reference/lsp", "/docs/explanation/architecture", "/playground"],
  sections: [
    {
      heading: "Module",
      body: md`
${table(
  ["Property", "Value"],
  [
    ["File", "`tiger-tla.wasm`"],
    ["Target", "`wasm32-freestanding`"],
    ["Imports", "none; instantiate with an empty import object"],
    ["Threads", "single-threaded; one worker"],
    ["Maximum buffer", "16 MiB (16,777,216 bytes) per input"],
    ["File system", "none"],
    ["Text encoding", "UTF-8"],
  ],
)}

\`\`\`js
const { instance } = await WebAssembly.instantiate(bytes, {});
const wasm = instance.exports;
\`\`\`
`,
    },
    {
      heading: "Exports",
      body: md`
${table(
  ["Export", "Signature", "Returns"],
  [
    ["`memory`", "`WebAssembly.Memory`", "The linear memory all pointers refer to."],
    ["`wasm_alloc`", "`(len: u32) -> ptr`", "A buffer of `len` bytes. 0 when `len` is 0, above 16 MiB, or allocation fails."],
    ["`wasm_free`", "`(ptr, len: u32) -> void`", "Frees a buffer. `len` must be the length it was allocated or returned with."],
    ["`wasm_result_len`", "`() -> u32`", "Byte length of the most recent result. 0 means the call produced no result."],
    ["`wasm_check`", "`(tla_ptr, tla_len, cfg_ptr, cfg_len, flags: u32) -> ptr`", "A JSON result object."],
    ["`wasm_pcal_translate`", "`(src_ptr, src_len) -> ptr`", "The translated module text, or a JSON error object."],
    ["`wasm_lsp_handle`", "`(req_ptr, req_len) -> ptr`", "A JSON array of LSP messages."],
    ["`wasm_lsp_reset`", "`() -> void`", "Discards the in-memory language-server state."],
  ],
)}
`,
    },
    {
      heading: "Calling convention",
      body: md`
1. Allocate an input buffer with \`wasm_alloc(len)\` and copy the UTF-8 bytes into \`memory.buffer\` at the returned pointer.
2. Call the function with pointer and length pairs.
3. Read \`wasm_result_len()\` bytes at the returned pointer.
4. Free the result with \`wasm_free(result_ptr, result_len)\`, and each input with its own length.

A returned pointer of 0 means no result was produced. \`memory.buffer\` is replaced whenever memory grows, so create typed-array views after the call, not before.

\`\`\`js
const enc = new TextEncoder();
const put = (text) => {
  const bytes = enc.encode(text);
  const ptr = wasm.wasm_alloc(bytes.length);
  new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
  return [ptr, bytes.length];
};

const [tla, tlaLen] = put(tlaSource);
const [cfg, cfgLen] = put(cfgSource);
const out = wasm.wasm_check(tla, tlaLen, cfg, cfgLen, 0);
const outLen = wasm.wasm_result_len();
const result = JSON.parse(new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, out, outLen)));
wasm.wasm_free(out, outLen);
wasm.wasm_free(tla, tlaLen);
wasm.wasm_free(cfg, cfgLen);
\`\`\`
`,
    },
    {
      heading: "wasm_check flags",
      body: md`
\`flags\` is a bit set. Add the values together.

${table(
  ["Value", "Bits", "Meaning"],
  [
    ["0", "0-1", "Tier `auto`."],
    ["1", "0-1", "Tier `general`."],
    ["2", "0-1", "Tier `bitpack`. Not in this build: returns `runtime_error`."],
    ["3", "0-1", "Tier `compare`."],
    ["4", "2", "Do not check for deadlock (CLI `-deadlock`)."],
    ["8", "3", "Symbolic backend (CLI `--symbolic`)."],
    ["16", "4", "Automatic symmetry reduction (CLI `--auto-symmetry`)."],
    ["32", "5", "Capture the state graph into the result."],
    ["64 and above", "6-31", "Reserved. Any set bit returns `runtime_error` with message `Unknown checker flags`."],
  ],
  ["right"],
)}

\`cfg_len\` may be 0 with a null \`cfg_ptr\`; the result is then a \`config_error\`. The module may \`EXTENDS\` or \`INSTANCE\` only the standard and bundled modules. Any other module name returns \`parse_error\` with message \`Cannot find source file for a module the TLA+ text uses.\`
`,
    },
    {
      heading: "wasm_check result",
      body: md`
\`\`\`json
{"status":"invariant","exit_code":12,"generated":13,"distinct":12,"depth":5,"violated_name":"NoLostUpdate","trace_text":"State 1: <Initial predicate>\n/\\ counter = 0\n...","message":"Invariant NoLostUpdate is violated.","symbolic_active":false,"symbolic_proved":false,"symbolic_k":0,"auto_sym_active":false,"auto_sym_blocks":0,"auto_sym_elems":0}
\`\`\`

${table(
  ["Field", "Type", "Present", "Meaning"],
  [
    ["`status`", "string", "always", "`ok`, `invariant`, `deadlock`, `property`, `action_property`, `assumption`, `assertion`, `tautology`, `parse_error`, `config_error`, `runtime_error`."],
    ["`exit_code`", "integer", "always", "The exit code the CLI would use for this status."],
    ["`generated`", "integer", "always", "States generated, counting duplicates."],
    ["`distinct`", "integer", "always", "Distinct states found."],
    ["`depth`", "integer", "always", "Depth of the search."],
    ["`violated_name`", "string", "violations", "The violated invariant or property."],
    ["`trace_text`", "string", "violations with a counterexample", "The counterexample states in TLC text format, separated by blank lines."],
    ["`message`", "string", "non-`ok`, and symbolic runs", "Human-readable reason."],
    ["`symbolic_active`", "boolean", "always", "True when flag 8 was set."],
    ["`symbolic_proved`", "boolean", "always", "True for an unbounded proof."],
    ["`symbolic_k`", "integer", "always", "Depth at which a symbolic run concluded; 0 otherwise."],
    ["`auto_sym_active`", "boolean", "always", "Whether symmetry reduction was applied."],
    ["`auto_sym_blocks`, `auto_sym_elems`", "integer", "always", "Symmetric constant sets found and the model values in them; 0 when inactive."],
    ["`auto_sym_fallback`", "string", "flag 16 set and not applied", "Why the unreduced search ran."],
    ["`vars`", "array of strings", "flag 32", "Variable names in declaration order."],
    ["`level_counts`", "array of integers", "flag 32", "Number of distinct states at each search depth, starting at depth 1."],
    ["`actions`", "array of strings", "flag 32, at most 5,000 states", "Action names. `graph.edge_acts` and `graph.in_act` index into this."],
    ["`states_text`", "array of strings", "flag 32, at most 5,000 states", "Each state in TLC text format, by state index."],
    ["`graph`", "object", "flag 32, at most 5,000 states", "The state graph. See below."],
  ],
)}

When the state space has more than 5,000 distinct states, \`actions\`, \`states_text\` and \`graph\` are omitted and \`vars\` and \`level_counts\` are still returned.

### graph

The graph is in compressed sparse row form. State indices run from 0 to \`state_count - 1\` in discovery order.

${table(
  ["Field", "Length", "Meaning"],
  [
    ["`state_count`", "", "Number of states."],
    ["`init_indices`", "initial states", "Indices of the initial states."],
    ["`offsets`", "`state_count + 1`", "The successors of state `i` are `edges[offsets[i]]` up to, not including, `edges[offsets[i + 1]]`."],
    ["`edges`", "transitions", "Target state index of each transition."],
    ["`edge_acts`", "transitions", "Index into `actions` of the action that makes each transition."],
    ["`parent`", "`state_count`", "The state from which each state was first reached; -1 for an initial state."],
    ["`level`", "`state_count`", "Search depth of each state; initial states are 1."],
    ["`in_act`", "`state_count`", "Index into `actions` of the action that first reached each state; -1 for an initial state."],
  ],
)}

\`\`\`json
{"state_count":12,"init_indices":[0],"offsets":[0,2,4,6,8,10,11,13,15,16,18,19,20],"edges":[1,2,3,4,4,5,6,7,7,8,8,9,0,9,10,10,11,0,11,0],"edge_acts":[0,1,0,1,0,1,0,1,0,1,0,1,2,0,1,0,1,2,0,2],"parent":[-1,0,0,1,1,2,3,3,4,6,7,9],"level":[1,2,2,3,3,3,4,4,4,5,5,6],"in_act":[-1,0,1,0,1,1,0,1,1,1,1,1]}
\`\`\`
`,
    },
    {
      heading: "Differences from CLI -json",
      body: md`
The two JSON objects describe the same run with different field sets. Code written for one does not read the other unchanged.

${table(
  ["Information", "CLI `-json`", "`wasm_check`"],
  [
    ["Verdict", "`status`", "`status`"],
    ["Exit code", "process exit status only", "`exit_code` field"],
    ["Violated invariant or property", "`name`", "`violated_name`"],
    ["Reason", "`message`", "`message`"],
    ["Counterexample states", "not included", "`trace_text`"],
    ["`generated`, `distinct`, `depth`", "yes", "yes"],
    ["`queue`", "yes", "no"],
    ["`init_generated`, `init_distinct`", "yes", "no"],
    ["`outdegree`", "yes", "no"],
    ["Lasso start (`loop_to`, `loopTo`)", "liveness violations", "no"],
    ["Simulation (`traces`, `avg_depth`, `seed`)", "with `-simulate`", "no"],
    ["Partial-order reduction (`por_*`)", "with `--por`", "no"],
    ["`symbolic_active`, `symbolic_proved`, `symbolic_k`", "only with `--symbolic`", "always"],
    ["`auto_sym_active`, `auto_sym_blocks`, `auto_sym_elems`", "only with `--auto-symmetry`", "always"],
    ["`auto_sym_fallback`", "when requested and not applied", "when requested and not applied"],
    ["State graph (`vars`, `actions`, `states_text`, `graph`, `level_counts`)", "no (`-dump` writes a file)", "with flag 32"],
  ],
)}

Capabilities of the two builds:

${table(
  ["Capability", "CLI", "WASM"],
  [
    ["Safety, deadlock and liveness checking", "yes", "yes"],
    ["Workers", "1 to 1024", "1"],
    ["Tiers", "`auto`, `general`, `bitpack`, `compare`", "`auto`, `general`, `compare`"],
    ["Native JIT", "x86_64 Linux, ARM64 macOS and Linux", "no"],
    ["`--symbolic`, `--auto-symmetry`", "yes", "yes (flags 8 and 16)"],
    ["`--por`, `--prove`, `-simulate`", "yes", "no"],
    ["`--trace`, `conform`", "yes", "no"],
    ["`-store`, checkpoints, `--cache`", "yes", "no"],
    ["User modules in other files", "yes", "no"],
    ["PlusCal translation", "`ttla pcal`", "`wasm_pcal_translate`"],
    ["Language server", "`ttla lsp`", "`wasm_lsp_handle`"],
  ],
)}
`,
    },
    {
      heading: "wasm_pcal_translate",
      body: md`
Input: the text of a module containing a PlusCal algorithm.

${table(
  ["Case", "Result bytes"],
  [
    ["Translation succeeds", "The whole module with the translation between `\\* BEGIN TRANSLATION` and `\\* END TRANSLATION`. Not JSON."],
    ["The module has no algorithm", "The input text, unchanged."],
    ["Translation fails", "A `wasm_check`-shaped JSON object with `status` `parse_error`, `exit_code` 150 and the error name in `message`."],
  ],
)}

No \`.cfg\` text is produced. A result that starts with \`{\` is the error object; module text starts with \`----\`.
`,
    },
    {
      heading: "wasm_lsp_handle",
      body: md`
Input: one JSON-RPC 2.0 message, with or without a \`Content-Length\` header. Result: a JSON array of the messages the server emits in response, which is \`[]\` for a notification that produces none.

\`\`\`json
[{"jsonrpc":"2.0","method":"textDocument/publishDiagnostics","params":{"uri":"file:///a.tla","diagnostics":[{"range":{"start":{"line":3,"character":0},"end":{"line":3,"character":4}},"severity":1,"source":"tiger-tla","code":"syntax-error","message":"Syntax error: ExpectedExpression"}]}}]
\`\`\`

The server instance is created on the first call and keeps its open documents until \`wasm_lsp_reset()\`. Methods and capabilities are those of the [language server reference](/docs/reference/lsp).
`,
    },
    {
      heading: "Worker protocol",
      body: md`
The site ships a Web Worker (\`worker.js\`) that owns one instance of the module. Messages are plain objects.

To the worker:

${table(
  ["Message", "Fields", "Effect"],
  [
    ["`check`", "`id`, `tla`, `cfg`, `deadlock`, `symbolic`, `symmetry`, `graph`", "Runs `wasm_check` on tier `auto`. A missing or false `deadlock` sets flag 4. A true `symbolic` or `symmetry` sets flag 8 or 16. Flag 32 is set unless `graph` is `false`. A module containing `--algorithm` or `--fair algorithm` is passed through `wasm_pcal_translate` first."],
    ["`lsp`", "`payload` (string)", "Passes the JSON-RPC text in `payload` to `wasm_lsp_handle`. Messages sent before `ready` are queued."],
    ["`lsp_reset`", "", "Calls `wasm_lsp_reset`."],
  ],
)}

From the worker:

${table(
  ["Message", "Fields", "Meaning"],
  [
    ["`ready`", "`bytes`", "The module is instantiated; `bytes` is its size."],
    ["`result`", "`id`, `result`", "The `wasm_check` object, plus `elapsed_ms` and `translated_pluscal` added by the worker."],
    ["`lsp`", "`payload` (string)", "One server message as JSON text. The array returned by `wasm_lsp_handle` is split into one `lsp` message per element."],
    ["`error`", "`message`", "The worker failed to load or run the module."],
  ],
)}
`,
    },
  ],
});
