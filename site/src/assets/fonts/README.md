# OG card fonts

Static TrueType fonts for the Edge OG PNG renderer (`@cf-wasm/og/workerd`,
Satori 0.32). Owned by P-01; P-06 imports `OG_FONTS` / `OG_FONT_FAMILY` from
`./index.ts`.

| File | Family | Weight | Source package | Glyphs |
|---|---|---|---|---|
| `inter-latin-400.ttf.bin` | Inter | 400 | `@expo-google-fonts/inter@0.4.2` (`400Regular/Inter_400Regular.ttf`) | 359 |
| `inter-latin-700.ttf.bin` | Inter | 700 | `@expo-google-fonts/inter@0.4.2` (`700Bold/Inter_700Bold.ttf`) | 359 |
| `jetbrains-mono-latin-400.ttf.bin` | JetBrains Mono | 400 | `@expo-google-fonts/jetbrains-mono@0.4.1` (`400Regular/JetBrainsMono_400Regular.ttf`) | 315 |
| `jetbrains-mono-latin-700.ttf.bin` | JetBrains Mono | 700 | `@expo-google-fonts/jetbrains-mono@0.4.1` (`700Bold/JetBrainsMono_700Bold.ttf`) | 315 |

Both families are licensed under the SIL Open Font License 1.1 with no
Reserved Font Names; the license texts are `OFL-*.txt` in this folder and must
ship alongside the fonts.

## Why `.ttf.bin`

`Cloudflare.Website.Vite` does not take custom module `rules`, so only
workerd's defaults apply in the Worker build: `*.wasm` CompiledWasm, `*.bin`
Data (`ArrayBuffer`), `*.txt|html|sql` Text. Naming the fonts `*.ttf.bin` makes
each import an `ArrayBuffer` (typed in `src/modules.d.ts`). Satori cannot read
WOFF2, so these are plain TTF (magic `00 01 00 00`).

## Subsetting

Packages fetched with `npm pack` (no install), then subset with fonttools
4.60.1, hinting dropped:

```sh
uvx --from fonttools==4.60.1 pyftsubset <font>.ttf --no-hinting --output-file=<name>.ttf.bin \
  --unicodes="U+0020-007E,U+00A0-00FF,U+0131,U+0152-0153,U+02C6,U+02DA,U+02DC,U+2000-206F,U+20AC,U+2122,U+2190-21FF,U+2200-22FF,U+2300-23FF,U+25A0-25FF,U+2713-2717"
```

Coverage after subsetting (each font only keeps what it actually has):

- Inter: Latin-1, general punctuation, arrows `← → ↑ ↓ ↔ ⇒ ⇔`, `≤ ≥ ≠ ≈ ∞`, `⌘ ⌥ ⇧`, `✓ ✗`.
- JetBrains Mono: Latin-1, arrows `← → ↔`, TLA+ math `∀ ∃ ∈ ∉ ∧ ∨ ⊆ ⊂ ≡ ≠ ≤ ≥`, `⌘`, `✕`.

Not covered by any font: `⇄` (use `↔` or ASCII `<->`), `∪`, `∩`. Satori renders
missing glyphs as blank boxes, so keep OG text inside these sets (TLA+ snippets
are ASCII: `/\`, `\/`, `\in`, `'`).
