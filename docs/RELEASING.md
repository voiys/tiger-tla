# Releasing `tiger-tla`

`origin` stays on GitHub (`git@github.com:voiys/tiger-tla.git`). TanStack Source mirrors the repo at [`https://source.tanstack.com/@voiys/tiger-tla`](https://source.tanstack.com/@voiys/tiger-tla) via GitHub sync (`main` branch, factory off), and hosts the profile skill at [`https://source.tanstack.com/skills/voiys/tiger-tla`](https://source.tanstack.com/skills/voiys/tiger-tla) (published from `skills/tiger-tla`).

## 1. Pre-release gates

```sh
zig build style-check
zig build test --summary all
zig build check-versions
zig build wasm && zig build wasm-core
cd site && bun run sync-assets && bun test
```

## 2. Version bump & release notes

Bump the version across all versioned manifests to `X.Y.Z`:

- `build.zig.zon`
- `skills/tiger-tla/SKILL.md`
- `server.json`
- `action.yml`
- `site/src/facts/identity.ts`
- `packaging/npm/package.json`
- `packaging/npm-ttla/package.json`
- `packaging/pypi/pyproject.toml`
- `packaging/pypi/src/tiger_tla/__init__.py`
- `sdk/js/package.json`

Add `.github/release-notes/vX.Y.Z.md`, then confirm sync:

```sh
zig build check-versions
```

## 3. GitHub Release & npm OIDC

After confirming and pushing `main` to GitHub:

```sh
gh workflow run release.yml -f tag=vX.Y.Z -f publish_npm=true
```

[`.github/workflows/release.yml`](../.github/workflows/release.yml) builds all release artifacts, publishes the GitHub Release, syncs packaging/playground metadata and `voiys/homebrew-tap`, and publishes `@tiger-tla/core` + `tiger-tla` via npm OIDC Trusted Publishers.

## 4. TanStack Source profile skill sync

Keep [`https://source.tanstack.com/skills/voiys/tiger-tla`](https://source.tanstack.com/skills/voiys/tiger-tla) in sync with `skills/tiger-tla` after releasing (initial publish: `v1` / `7d616db`).

### Local release (current flow)

Uses the `src` CLI (installed at `~/.source/bin/src`; override with `SRC_BIN`):

```sh
mise run publish-skill-dry   # runs: src skill publish ./skills/tiger-tla --dry-run
mise run publish-skill       # runs: src skill publish ./skills/tiger-tla
```

Only changed files are uploaded, and each change bumps the skill version.

### Optional CI automation (not wired yet)

If automating this in CI later (requires minting a TanStack Source token first): push the contents of `skills/tiger-tla` to `https://source.tanstack.com/skills/voiys/tiger-tla.git` on `main` using that token (no force-push).
