import { defineDoc, md, table } from "../support.ts";

/**
 * Every editor snippet below is copied from `docs/LSP.md` without changes.
 * The LSP reference (`/docs/reference/lsp`) lists what the server answers.
 */
export const editorLsp = defineDoc({
  quadrant: "guides",
  slug: "editor-lsp",
  title: "Set up your editor",
  description:
    "Connect Neovim, Helix, Zed or VS Code to tiger-tla's built-in language server: copy-paste config per editor, a quick check, and fixes for a silent server.",
  directAnswer:
    "Point your editor at the command `ttla lsp`. It starts a Language Server Protocol 3.17 server over stdio for `.tla` and `.cfg` files, with diagnostics, quick-fixes, completion, hover, go-to-definition, references and semantic highlighting. The server is part of the same binary as the checker, so there is nothing else to install.",
  keywords: ["lsp", "language server", "editor", "neovim", "nvim-lspconfig", "helix", "zed", "vs code", "vscode-languageclient", "diagnostics"],
  order: 4,
  relatedPaths: ["/docs/reference/lsp", "/docs/guides/pluscal", "/docs/tutorials/first-spec", "/docs/reference/cli"],
  sections: [
    {
      heading: "Before you start",
      body: md`
Make sure the editor can find the binary. From the environment the editor is launched in:

\`\`\`sh
ttla -version
\`\`\`

If that fails inside the editor but works in a terminal, put the absolute path (\`command -v ttla\`) in the configuration below instead of \`ttla\`.
`,
    },
    {
      heading: "Neovim",
      body: md`
### Neovim 0.11+ (\`vim.lsp.config\`)

\`\`\`lua
vim.filetype.add({
  extension = {
    tla = "tlaplus",
    cfg = "tlaplus-cfg",
  },
})

vim.lsp.config("tiger_tla", {
  cmd = { "ttla", "lsp" },
  filetypes = { "tlaplus", "tlaplus-cfg" },
  root_markers = { ".git" },
})

vim.lsp.enable("tiger_tla")
\`\`\`

### \`nvim-lspconfig\` (Neovim 0.10)

\`\`\`lua
local lspconfig = require("lspconfig")
local configs = require("lspconfig.configs")

if not configs.tiger_tla then
  configs.tiger_tla = {
    default_config = {
      cmd = { "ttla", "lsp" },
      filetypes = { "tlaplus", "tlaplus-cfg" },
      root_dir = lspconfig.util.find_git_ancestor,
      single_file_support = true,
    },
  }
end

lspconfig.tiger_tla.setup({})
\`\`\`

For the 0.10 form, add the same \`vim.filetype.add\` block as above so \`.tla\` and \`.cfg\` files get the two filetypes.
`,
    },
    {
      heading: "Helix",
      body: md`
Add to \`~/.config/helix/languages.toml\`:

\`\`\`toml
[language-server.tiger-tla]
command = "ttla"
args = ["lsp"]

[[language]]
name = "tlaplus"
scope = "source.tlaplus"
file-types = ["tla", "cfg"]
comment-token = "\\*"
language-servers = ["tiger-tla"]
\`\`\`

Run \`hx --health tlaplus\` to confirm Helix found the server.
`,
    },
    {
      heading: "Zed",
      body: md`
Add a custom language server in \`~/.config/zed/settings.json\` (or via a local Zed extension declaring the \`tiger-tla\` server):

\`\`\`json
{
  "lsp": {
    "tiger-tla": {
      "binary": {
        "path": "ttla",
        "arguments": ["lsp"]
      }
    }
  },
  "languages": {
    "TLA+": {
      "language_servers": ["tiger-tla"]
    }
  }
}
\`\`\`
`,
    },
    {
      heading: "VS Code",
      body: md`
Configure a generic stdio LSP client extension (such as \`vscode-languageclient\` in a workspace extension or the TLA+ extension's custom language server path) to launch:

\`\`\`json
{
  "command": "ttla",
  "args": ["lsp"],
  "documentSelector": [
    { "scheme": "file", "language": "tlaplus" },
    { "scheme": "file", "pattern": "**/*.tla" },
    { "scheme": "file", "pattern": "**/*.cfg" }
  ]
}
\`\`\`

Minimal \`extension.ts\` using \`vscode-languageclient\`:

\`\`\`ts
import * as vscode from "vscode";
import { LanguageClient } from "vscode-languageclient/node";

let client: LanguageClient;

export function activate() {
  client = new LanguageClient(
    "tiger-tla",
    "tiger-tla Language Server",
    { command: "ttla", args: ["lsp"] },
    {
      documentSelector: [
        { scheme: "file", pattern: "**/*.tla" },
        { scheme: "file", pattern: "**/*.cfg" },
      ],
    }
  );
  client.start();
}

export function deactivate() {
  return client?.stop();
}
\`\`\`
`,
    },
    {
      heading: "Any other editor",
      body: md`
Any LSP client that can start a stdio server works. Give it:

${table(
  ["Setting", "Value"],
  [
    ["Command", "`ttla lsp`"],
    ["Transport", "stdio"],
    ["Files", "`*.tla` and `*.cfg`"],
    ["Initialization options", "none"],
  ],
)}

Open the \`.cfg\` and its \`.tla\` in the same session. The server then links the two: go-to-definition jumps from a name in the \`.cfg\` to the operator in the module, an undefined name in the \`.cfg\` is an error, and a \`CONSTANT\` with no assignment is flagged in the module.
`,
    },
    {
      heading: "Check that it works",
      body: md`
Open a \`.tla\` file and make it wrong on purpose. Remove the \`UNCHANGED\` line from an action that leaves a variable alone:

\`\`\`tla
Read(w) ==
  /\ pc[w] = "read"
  /\ local' = [local EXCEPT ![w] = counter]
  /\ pc' = [pc EXCEPT ![w] = "write"]
\`\`\`

The name \`Read\` gets a warning:

\`\`\`text
Action 'Read' does not specify next-state value for: counter
\`\`\`

Ask the editor for code actions on that line and apply **Add UNCHANGED counter**. It appends \`/\ UNCHANGED counter\` to the action and the warning goes away.

Then hover \`EXCEPT\`, or a standard-library name such as \`Cardinality\`. A popup with a one-line description means hover is live:

\`\`\`text
Cardinality(S)
From FiniteSets (arity 1). Number of elements in finite set S.
\`\`\`
`,
    },
    {
      heading: "If nothing happens",
      body: md`
${table(
  ["Symptom", "Check"],
  [
    [
      "No diagnostics, no hover",
      "The server did not start. Run `ttla lsp` in a terminal: it should wait silently for input (Ctrl-C to quit). If the shell says command not found, use the absolute path in the editor config.",
    ],
    [
      "Works for `.tla`, not for `.cfg`",
      "The `.cfg` file type is not mapped to the server. In Neovim, the `vim.filetype.add` block is missing; in VS Code, add the `**/*.cfg` pattern.",
    ],
    [
      "A `.cfg` shows no diagnostics and go-to-definition does nothing",
      "The matching `.tla` is not open. The server links a `.cfg` to a module only when both are open in the same session; it does not read the module from disk.",
    ],
    [
      "Highlighting does not change",
      "Semantic tokens are off in the editor or overridden by the theme. The server sends them only on request (`textDocument/semanticTokens/full`).",
    ],
    [
      "A request fails with `Method not found`",
      "The editor asked for something the server does not provide, such as formatting or rename. The full list is in the [LSP reference](/docs/reference/lsp).",
    ],
  ],
)}
`,
    },
  ],
});
