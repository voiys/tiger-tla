import { FACTS } from "../facts.ts";
import { defineDoc, md, table } from "../support.ts";

export const lspReference = defineDoc({
  quadrant: "reference",
  slug: "lsp",
  title: "Language server reference",
  description:
    "LSP 3.17 capabilities of ttla lsp: supported requests and notifications, the initialize result, diagnostic codes, quick-fixes and the token legend.",
  directAnswer:
    "`ttla lsp` is a Language Server Protocol 3.17 server on stdio for `.tla` and `.cfg` files. It answers eight requests: completion, hover, definition, references, document symbols, signature help, code actions and full semantic tokens. It publishes diagnostics with twelve codes and uses UTF-16 positions with incremental text sync.",
  keywords: ["lsp", "language server protocol", "capabilities", "semantic tokens", "diagnostics", "code actions", "completion", "hover", "json-rpc"],
  order: 3,
  relatedPaths: ["/docs/guides/editor-lsp", "/docs/reference/cli", "/docs/reference/wasm-api", "/docs/reference/tla-syntax"],
  sections: [
    {
      heading: "Invocation",
      body: md`
${table(
  ["Property", "Value"],
  [
    ["Command", "`ttla lsp`"],
    ["Options", "none"],
    ["Transport", "stdin / stdout, JSON-RPC 2.0 with `Content-Length` headers"],
    ["Protocol version", "LSP 3.17"],
    ["Documents", "TLA+ modules (`.tla`, including PlusCal algorithms) and TLC configuration files (`.cfg`)"],
    ["Position encoding", "`utf-16`"],
    ["Server info", `\`{"name": "tiger-tla", "version": "${FACTS.version}"}\``],
    ["File access", "None. Only documents sent with `textDocument/didOpen` are analysed."],
  ],
)}

A \`.cfg\` document is linked to an open \`.tla\` document with the same base name. Cross-file diagnostics, definition and references apply while both are open.
`,
    },
    {
      heading: "Initialize result",
      body: md`
The \`result\` of \`initialize\`, as sent by version ${FACTS.version}:

\`\`\`json
{
  "capabilities": {
    "positionEncoding": "utf-16",
    "textDocumentSync": { "openClose": true, "change": 2, "save": true },
    "semanticTokensProvider": {
      "legend": {
        "tokenTypes": ["namespace", "keyword", "variable", "enumMember", "function", "parameter", "operator", "number", "string", "comment", "property", "macro"],
        "tokenModifiers": ["declaration", "definition", "readonly", "modification", "defaultLibrary"]
      },
      "full": true
    },
    "completionProvider": { "triggerCharacters": ["\\", "!", ".", "'"] },
    "hoverProvider": true,
    "definitionProvider": true,
    "referencesProvider": true,
    "documentSymbolProvider": true,
    "signatureHelpProvider": { "triggerCharacters": ["(", ","] },
    "codeActionProvider": { "codeActionKinds": ["quickfix"] }
  },
  "serverInfo": { "name": "tiger-tla", "version": "${FACTS.version}" }
}
\`\`\`

\`textDocumentSync.change\` 2 is incremental sync. Client capabilities and \`initializationOptions\` are not read.
`,
    },
    {
      heading: "Requests",
      body: md`
${table(
  ["Method", "Supported", "Result"],
  [
    ["`initialize`", "yes", "The object above."],
    ["`shutdown`", "yes", "`null`."],
    ["`textDocument/completion`", "yes", "`CompletionList` with `isIncomplete: false`."],
    ["`textDocument/hover`", "yes", "`Hover` with Markdown contents and a range, or `null`."],
    ["`textDocument/definition`", "yes", "One `Location`, or `null`. Works from a `.cfg` name to the `.tla` definition."],
    ["`textDocument/references`", "yes", "`Location[]` across the open `.tla` and `.cfg`."],
    ["`textDocument/documentSymbol`", "yes", "`DocumentSymbol[]`: the module, constants, variables and operators."],
    ["`textDocument/signatureHelp`", "yes", "`SignatureHelp` inside an operator call, or `null`."],
    ["`textDocument/codeAction`", "yes", "`CodeAction[]` of kind `quickfix`, each with a `WorkspaceEdit`."],
    ["`textDocument/semanticTokens/full`", "yes", "`SemanticTokens` with the relative-encoded `data` array."],
    ["`textDocument/semanticTokens/range`, `.../full/delta`", "no", "Error -32601."],
    ["`textDocument/formatting`, `rangeFormatting`", "no", "Error -32601."],
    ["`textDocument/rename`, `prepareRename`", "no", "Error -32601."],
    ["`textDocument/declaration`, `typeDefinition`, `implementation`", "no", "Error -32601."],
    ["`textDocument/documentHighlight`, `foldingRange`, `inlayHint`, `codeLens`", "no", "Error -32601."],
    ["`workspace/symbol`, `workspace/executeCommand`", "no", "Error -32601."],
    ["`completionItem/resolve`, `codeAction/resolve`", "no", "Error -32601. Items are returned complete."],
  ],
)}
`,
    },
    {
      heading: "Notifications",
      body: md`
${table(
  ["Method", "Direction", "Handling"],
  [
    ["`initialized`", "client to server", "Accepted, no action."],
    ["`textDocument/didOpen`", "client to server", "Stores the document and publishes diagnostics."],
    ["`textDocument/didChange`", "client to server", "Applies the incremental edits and publishes diagnostics."],
    ["`textDocument/didSave`", "client to server", "Publishes diagnostics."],
    ["`textDocument/didClose`", "client to server", "Drops the document."],
    ["`$/cancelRequest`, `$/setTrace`", "client to server", "Accepted, no action."],
    ["`exit`", "client to server", "Ends the process."],
    ["`textDocument/publishDiagnostics`", "server to client", "Sent for the changed document and for its linked `.tla` or `.cfg`."],
    ["Any other notification", "client to server", "Ignored."],
  ],
)}

The server sends no requests to the client and registers no capabilities dynamically.
`,
    },
    {
      heading: "Diagnostics",
      body: md`
Every diagnostic has \`source\` \`"tiger-tla"\` and one of these \`code\` values. Severity 1 is Error, 2 is Warning.

${table(
  ["Code", "Severity", "File", "Raised when"],
  [
    ["`syntax-error`", "1", "`.tla`", "The module does not parse. Analysis continues after the error where it can."],
    ["`unexpected-char`", "1", "`.tla`", "A character that is not part of TLA+."],
    ["`unterminated-comment`", "1", "`.tla`", "A `(*` with no closing `*)`."],
    ["`unterminated-string`", "1", "`.tla`", "A string literal with no closing quote."],
    ["`unknown-module`", "1", "`.tla`", "`EXTENDS` names a module the server cannot resolve: `Unknown module 'Name'`."],
    ["`arity-mismatch`", "1", "`.tla`", "An operator is applied to the wrong number of arguments."],
    ["`missing-unchanged`", "2", "`.tla`", "An action gives no next-state value for a variable: `Action 'Read' does not specify next-state value for: counter`."],
    ["`pluscal-error`", "1", "`.tla`", "The PlusCal algorithm in the module does not translate."],
    ["`unassigned-constant`", "1", "`.tla`", "A `CONSTANT` has no assignment in the linked `.cfg`."],
    ["`cfg-syntax-error`", "1", "`.cfg`", "The configuration file does not parse."],
    ["`cfg-undefined-ref`", "1", "`.cfg`", "A directive names an operator the linked module does not define: `Undefined operator 'Nope' referenced in config`."],
    ["`cfg-undeclared-constant`", "2", "`.cfg`", "The configuration assigns a constant the linked module does not declare."],
  ],
  ["left", "right"],
)}
`,
    },
    {
      heading: "Code actions",
      body: md`
All actions have kind \`quickfix\` and carry a complete \`edit\`.

${table(
  ["Title", "Edit"],
  [
    ["`Add UNCHANGED <vars>`", "Appends `/\\ UNCHANGED <vars>` to the action."],
    ["`Update call to <n> argument(s)`", "Rewrites the call to the operator's arity."],
    ["`Replace with '<name>'`", "Replaces a misspelled identifier or module name with the closest known one."],
    ["`Define '<name>' in spec`", "Adds a stub `<name> == TRUE` to the module for a name the `.cfg` references."],
    ["`Declare CONSTANT <name> in spec`", "Adds a `CONSTANT` declaration to the module."],
    ["`Assign CONSTANT <name> in config`", "Adds an assignment for the constant to the `.cfg`."],
  ],
)}
`,
    },
    {
      heading: "Semantic tokens",
      body: md`
Token types, in legend order (the index is the value used in \`data\`):

${table(
  ["Index", "Type", "Used for"],
  [
    ["0", "`namespace`", "Module names: the header, `EXTENDS` entries and instances"],
    ["1", "`keyword`", "TLA+ and PlusCal keywords, `.cfg` directives"],
    ["2", "`variable`", "`VARIABLE`s and PlusCal variables, including `pc` and `stack`"],
    ["3", "`enumMember`", "`CONSTANT`s; in a `.cfg`, constants and model values"],
    ["4", "`function`", "Operator names, user-defined and library"],
    ["5", "`parameter`", "Operator parameters, bound variables and unresolved identifiers"],
    ["6", "`operator`", "Operator symbols and separators"],
    ["7", "`number`", "Numeric literals"],
    ["8", "`string`", "String literals"],
    ["9", "`comment`", "Comments"],
    ["10", "`property`", "Record fields"],
    ["11", "`macro`", "PlusCal labels"],
  ],
  ["right"],
)}

Token modifiers, in bit order:

${table(
  ["Bit", "Modifier", "Used for"],
  [
    ["0", "`declaration`", "The declaring occurrence of a module, variable, constant or PlusCal label"],
    ["1", "`definition`", "The defining occurrence of an operator"],
    ["2", "`readonly`", "`CONSTANT`s"],
    ["3", "`modification`", "A primed variable (`x'`)"],
    ["4", "`defaultLibrary`", "Names from the standard and bundled modules"],
  ],
  ["right"],
)}
`,
    },
    {
      heading: "Completion and hover sources",
      body: md`
${table(
  ["Context", "Completion offers", "Hover shows"],
  [
    ["After a backslash", "Backslash operators such as `\\in`, `\\cup`, `\\A`", "A one-line description of the operator"],
    ["After `EXTENDS`", "Standard and bundled module names", ""],
    ["A name in a `.tla`", "Operators, variables and constants in scope", "The definition text and arity; for a constant, its `.cfg` assignment"],
    ["A standard-library name", "", "Signature, module and a one-line description"],
    ["A keyword such as `EXCEPT`", "", "A usage example"],
    ["Start of a `.cfg` line", "Directive names with a one-line description", ""],
    ["After a `.cfg` directive", "Operators of the linked module", "The operator's definition"],
  ],
)}
`,
    },
    {
      heading: "Errors",
      body: md`
${table(
  ["Code", "Message", "Cause"],
  [
    ["-32700", "`Parse error`", "The message body is not valid JSON."],
    ["-32600", "`Invalid Request`, `Missing method`, `Invalid method`", "The message is not a JSON-RPC request object, or `method` is absent or not a string."],
    ["-32601", "`Method not found`", "A request for a method not in the table above."],
  ],
  ["right"],
)}

A malformed message never ends the server; it answers with one of these and continues.
`,
    },
    {
      heading: "In the browser",
      body: md`
The WebAssembly build exposes the same server core through \`wasm_lsp_handle\`: it takes one JSON-RPC message, with or without the \`Content-Length\` header, and returns a JSON array of the messages the server would have written. Capabilities, diagnostics and results are identical to the stdio server. See the [WASM API reference](/docs/reference/wasm-api).
`,
    },
  ],
});
