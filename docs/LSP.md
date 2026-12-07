# Editor Setup (`tiger-tla lsp`)

`tiger-tla lsp` starts a built-in Language Server Protocol 3.17 server over stdio for `.tla` (TLA+ and PlusCal) and `.cfg` (TLC configuration) files.

## Features

- **Diagnostics:** Syntax errors with partial recovery, unknown `EXTENDS` modules, operator arity errors, PlusCal translation errors, actions missing primed or `UNCHANGED` variables, undefined `.cfg` references, and unassigned `CONSTANTS`.
- **Quick-fixes (`codeAction`):** Insert missing `UNCHANGED`, assign unassigned `CONSTANT`s in `.cfg`, declare undeclared `CONSTANT`s or stub operators in `.tla`, replace misspelled identifiers/modules, and fix call arity.
- **Semantic tokens (`semanticTokens/full`):** Distinct tokens for `VARIABLE`s, primed `VARIABLE'`s (`modification`), `CONSTANT`s (`readonly`), operators, parameters, record fields, PlusCal labels, and comments.
- **Navigation & intelligence:** Hover (showing `.cfg` constant assignments, operator definitions, standard library and 49 bundled CommunityModules docs), completion (including `\...` operators, `EXTENDS` modules, `.cfg` sections and operators), go-to-definition (including `.cfg` → `.tla`), find references across `.tla` and `.cfg`, document symbols, and signature help.

---

## Neovim (`nvim-lspconfig` / built-in `vim.lsp.config`)

### Neovim 0.11+ (`vim.lsp.config`)

```lua
vim.filetype.add({
  extension = {
    tla = "tlaplus",
    cfg = "tlaplus-cfg",
  },
})

vim.lsp.config("tiger_tla", {
  cmd = { "tiger-tla", "lsp" },
  filetypes = { "tlaplus", "tlaplus-cfg" },
  root_markers = { ".git" },
})

vim.lsp.enable("tiger_tla")
```

### `nvim-lspconfig` (Neovim 0.10)

```lua
local lspconfig = require("lspconfig")
local configs = require("lspconfig.configs")

if not configs.tiger_tla then
  configs.tiger_tla = {
    default_config = {
      cmd = { "tiger-tla", "lsp" },
      filetypes = { "tlaplus", "tlaplus-cfg" },
      root_dir = lspconfig.util.find_git_ancestor,
      single_file_support = true,
    },
  }
end

lspconfig.tiger_tla.setup({})
```

---

## Helix

Add to `~/.config/helix/languages.toml`:

```toml
[language-server.tiger-tla]
command = "tiger-tla"
args = ["lsp"]

[[language]]
name = "tlaplus"
scope = "source.tlaplus"
file-types = ["tla", "cfg"]
comment-token = "\\*"
language-servers = ["tiger-tla"]
```

---

## Zed

Add a custom language server in `~/.config/zed/settings.json` (or via a local Zed extension declaring the `tiger-tla` server):

```json
{
  "lsp": {
    "tiger-tla": {
      "binary": {
        "path": "tiger-tla",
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
```

---

## VS Code

Configure a generic stdio LSP client extension (such as `vscode-languageclient` in a workspace extension or the TLA+ extension's custom language server path) to launch:

```json
{
  "command": "tiger-tla",
  "args": ["lsp"],
  "documentSelector": [
    { "scheme": "file", "language": "tlaplus" },
    { "scheme": "file", "pattern": "**/*.tla" },
    { "scheme": "file", "pattern": "**/*.cfg" }
  ]
}
```

Minimal `extension.ts` using `vscode-languageclient`:

```ts
import * as vscode from "vscode";
import { LanguageClient } from "vscode-languageclient/node";

let client: LanguageClient;

export function activate() {
  client = new LanguageClient(
    "tiger-tla",
    "tiger-tla Language Server",
    { command: "tiger-tla", args: ["lsp"] },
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
```
