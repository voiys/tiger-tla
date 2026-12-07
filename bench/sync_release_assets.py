#!/usr/bin/env python3
"""Sync moving-target release assets (benchmark card & WASM playground stats) from README.md.

Single source of truth: the benchmark table in README.md.
Run automatically by .github/workflows/release.yml and .github/workflows/pages.yml.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_time_s(cell: str) -> float:
    clean = re.sub(r"[*_`~]", "", cell).strip()
    m = re.search(r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(ms|s)\b", clean)
    if not m:
        raise ValueError(f"Cannot parse time from: {cell!r}")
    val = float(m.group(1).replace(",", ""))
    return val / 1000.0 if m.group(2) == "ms" else val


def parse_ram_mb(cell: str) -> float:
    clean = re.sub(r"[*_`~]", "", cell).strip()
    m = re.search(r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(MB|GB)\b", clean, re.IGNORECASE)
    if not m:
        raise ValueError(f"Cannot parse memory from: {cell!r}")
    val = float(m.group(1).replace(",", ""))
    return val * 1000.0 if m.group(2).upper() == "GB" else val


def parse_readme_benchmarks(readme_path: Path) -> dict:
    text = readme_path.read_text(encoding="utf-8")
    rows = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("| Checker |"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                if rows:
                    break
                continue
            if re.match(r"^\|\s*---", line):
                continue
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cols) < 5:
                continue
            raw_name = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cols[0])
            name = re.sub(r"[*`]", "", raw_name).strip()
            quick_str = re.sub(r"[*`]", "", cols[1]).strip()
            suite2_raw = re.sub(r"[*`]", "", cols[2]).strip()
            speedup_str = re.sub(r"[*`]", "", cols[3]).strip()
            ram_parts = [re.sub(r"[*`]", "", p).strip() for p in cols[4].split("/")]
            quick_ram = ram_parts[0]
            suite2_ram = ram_parts[-1]

            is_tlc = "TLC" in name
            is_tiger = name.lower() == "tiger-tla"
            has_timeout = "timeout" in suite2_raw.lower()
            suite2_s = parse_time_s(suite2_raw)
            ram_mb = parse_ram_mb(suite2_ram)
            display_name = "Java TLC 1.8*" if is_tlc else name
            display_time = f"{suite2_s:.2f} s" if suite2_s < 80 else f"{suite2_s:.1f} s"
            if has_timeout:
                display_time += "*"

            rows.append({
                "name": name,
                "display_name": display_name,
                "is_tiger": is_tiger,
                "is_tlc": is_tlc,
                "has_timeout": has_timeout,
                "quick_str": quick_str,
                "quick_s": parse_time_s(quick_str),
                "suite2_s": suite2_s,
                "suite2_str": display_time,
                "speedup_str": speedup_str,
                "quick_ram_str": quick_ram,
                "suite2_ram_str": suite2_ram,
                "suite2_ram_mb": ram_mb,
            })

    if not rows:
        raise RuntimeError(f"No benchmark rows found in {readme_path}")

    tiger = next((r for r in rows if r["is_tiger"]), rows[0])
    rivals = [r for r in rows if not r["is_tiger"] and not r["is_tlc"]]
    fastest_rival = min(rivals, key=lambda r: r["suite2_s"]) if rivals else None
    tlc = next((r for r in rows if r["is_tlc"]), None)

    return {
        "tiger": tiger,
        "fastest_rival": fastest_rival,
        "tlc": tlc,
        "rows": rows,
    }


def render_social_preview_html(mark_uri: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1280px;
    height: 640px;
    overflow: hidden;
    background: #efe5d1;
    color: #121211;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Inter", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .card {{
    width: 1280px;
    height: 640px;
    display: grid;
    grid-template-columns: 730px 1fr;
    background:
      radial-gradient(circle at 12% 18%, rgba(255,255,255,0.45), transparent 55%),
      linear-gradient(135deg, #f3ead7 0%, #eadec6 100%);
    border: 14px solid #121211;
  }}
  .left {{
    padding: 58px 48px 50px 58px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 12px;
    font-family: "SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #121211;
  }}
  .pill {{
    background: #e8320a;
    color: #f6efe0;
    padding: 5px 11px;
    font-size: 13px;
    letter-spacing: 0.1em;
  }}
  .hero {{
    margin: auto 0;
    padding-bottom: 12px;
  }}
  h1 {{
    font-size: 108px;
    line-height: 0.92;
    font-weight: 900;
    letter-spacing: -0.045em;
    color: #121211;
  }}
  .sub {{
    margin-top: 24px;
    font-size: 30px;
    line-height: 1.32;
    font-weight: 600;
    color: #2b2926;
    max-width: 610px;
  }}
  .sub em {{
    font-style: normal;
    color: #d92d07;
    font-weight: 800;
  }}
  .footer {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-top: 3px solid #121211;
    padding-top: 20px;
    font-family: "SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace;
    font-size: 15px;
    font-weight: 700;
    color: #2b2926;
  }}
  .tags {{
    display: flex;
    gap: 12px;
    font-size: 13.5px;
    color: #5c564c;
  }}
  .right {{
    position: relative;
    overflow: hidden;
    border-left: 4px solid #121211;
    background: #121211;
  }}
  .art {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center;
    display: block;
  }}
</style>
</head>
<body>
  <div class="card">
    <div class="left">
      <div class="eyebrow">
        <span class="pill">TLA+ / PlusCal</span>
        <span>Drop-in TLC Replacement</span>
      </div>

      <div class="hero">
        <h1>tiger-tla</h1>
        <p class="sub">
          The fastest drop-in <em>TLA+ model checker</em>.<br />
          Zero JVM. Instant start. Full TLC parity.
        </p>
      </div>

      <div class="footer">
        <span>github.com/voiys/tiger-tla</span>
        <span class="tags">
          <span>Native &amp; WASM</span>
          <span>·</span>
          <span>Zig</span>
          <span>·</span>
          <span>MIT</span>
        </span>
      </div>
    </div>

    <div class="right">
      <img class="art" src="{mark_uri}" alt="tiger-tla mark" />
    </div>
  </div>
</body>
</html>
"""


def render_benchmark_card_html(data: dict, tag: str | None) -> str:
    rows = data["rows"]
    tiger = data["tiger"]
    rival = data["fastest_rival"]
    tlc = data["tlc"]

    max_time = max(r["suite2_s"] for r in rows)
    max_ram = max(r["suite2_ram_mb"] for r in rows)
    ram_sorted = sorted(rows, key=lambda r: r["suite2_ram_mb"])

    def time_row(r: dict) -> str:
        cls = "row winner" if r["is_tiger"] else ("row tlc" if r["is_tlc"] else "row")
        pct = max(3.5, min(100.0, (r["suite2_s"] / max_time) * 100.0))
        return (
            f'<div class="{cls}">'
            f'<div class="name">{html.escape(r["display_name"])}</div>'
            f'<div class="track"><div class="bar" style="width: {pct:.1f}%"></div></div>'
            f'<div class="val">{html.escape(r["suite2_str"])}</div>'
            f'</div>'
        )

    def ram_row(r: dict) -> str:
        cls = "row winner" if r["is_tiger"] else ("row tlc" if r["is_tlc"] else "row")
        pct = max(4.0, min(100.0, (r["suite2_ram_mb"] / max_ram) * 100.0))
        val = f"{r['suite2_ram_mb']:,.0f} MB"
        return (
            f'<div class="{cls}">'
            f'<div class="name">{html.escape(r["display_name"])}</div>'
            f'<div class="track"><div class="bar" style="width: {pct:.1f}%"></div></div>'
            f'<div class="val">{html.escape(val)}</div>'
            f'</div>'
        )

    time_rows_html = "\n          ".join(time_row(r) for r in rows)
    ram_rows_html = "\n          ".join(ram_row(r) for r in ram_sorted)

    vs_rival = ""
    if rival and tiger["suite2_s"] > 0:
        ratio = rival["suite2_s"] / tiger["suite2_s"]
        short_rival = rival["name"].split()[0]
        vs_rival = f" — <strong>{ratio:.2f}× faster</strong> than {html.escape(short_rival)}"

    ram_callout = "Disk-spilling BFS under <code>-fpmem</code> for state spaces larger than RAM."
    if rival and tlc and tiger["suite2_ram_mb"] > 0:
        r_ratio = rival["suite2_ram_mb"] / tiger["suite2_ram_mb"]
        t_ratio = tlc["suite2_ram_mb"] / tiger["suite2_ram_mb"]
        short_rival = rival["name"].split()[0]
        ram_callout = (
            f"<strong>{r_ratio:.1f}× less RAM</strong> than {html.escape(short_rival)} and "
            f"<strong>{t_ratio:.1f}× less</strong> than Java TLC — plus disk-spilling BFS under <code>-fpmem</code>."
        )

    tlc_quick = tlc["quick_str"] if tlc else "10.64 s"
    badge_text = f"{html.escape(tag)} · #1 Speed · #1 Peak RAM" if tag else "#1 Speed · #1 Peak RAM"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1280px;
    height: 720px;
    overflow: hidden;
    background: #efe5d1;
    color: #121211;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Inter", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .canvas {{
    width: 1280px;
    height: 720px;
    border: 14px solid #121211;
    background: linear-gradient(155deg, #f4ebda 0%, #eadec6 100%);
    padding: 40px 50px 34px 50px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-bottom: 3px solid #121211;
    padding-bottom: 18px;
  }}
  .title-block h1 {{
    font-size: 42px;
    font-weight: 900;
    letter-spacing: -0.03em;
    line-height: 1.05;
  }}
  .title-block h1 span {{ color: #e8320a; }}
  .title-block p {{
    margin-top: 6px;
    font-family: "SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace;
    font-size: 14px;
    font-weight: 600;
    color: #4f4a41;
  }}
  .badge {{
    background: #121211;
    color: #f4ebda;
    font-family: "SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace;
    font-size: 13px;
    font-weight: 700;
    padding: 8px 14px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    white-space: nowrap;
  }}
  .charts {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 48px;
    margin-top: 24px;
    flex: 1;
  }}
  .panel h2 {{
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -0.01em;
    margin-bottom: 4px;
  }}
  .panel .hint {{
    font-family: "SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
    color: #5c564c;
    margin-bottom: 18px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }}
  .rows {{
    display: flex;
    flex-direction: column;
    gap: 17px;
  }}
  .row {{
    display: grid;
    grid-template-columns: 165px 1fr 94px;
    align-items: center;
    gap: 12px;
  }}
  .name {{
    font-family: "SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace;
    font-size: 15px;
    font-weight: 700;
    color: #2b2926;
    white-space: nowrap;
  }}
  .row.winner .name {{ color: #e8320a; font-weight: 900; }}
  .track {{
    height: 32px;
    background: rgba(18, 18, 17, 0.08);
    border: 1.5px solid rgba(18, 18, 17, 0.22);
  }}
  .bar {{ height: 100%; background: #3d3933; }}
  .row.winner .bar {{ background: #e8320a; }}
  .row.tlc .bar {{
    background: repeating-linear-gradient(-45deg, #7c7568, #7c7568 6px, #645e53 6px, #645e53 12px);
  }}
  .val {{
    font-family: "SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace;
    font-size: 15px;
    font-weight: 800;
    text-align: right;
    color: #121211;
    white-space: nowrap;
  }}
  .row.winner .val {{ color: #e8320a; }}
  .callout {{
    margin-top: 20px;
    padding: 13px 15px;
    border-left: 4px solid #e8320a;
    background: rgba(232, 50, 10, 0.08);
    font-size: 14px;
    line-height: 1.38;
    font-weight: 600;
    color: #1f1d1a;
  }}
  .footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-top: 2px solid rgba(18, 18, 17, 0.25);
    padding-top: 14px;
    font-family: "SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace;
    font-size: 13px;
    font-weight: 700;
    color: #4f4a41;
  }}
  .footer strong {{ color: #121211; }}
</style>
</head>
<body>
  <div class="canvas">
    <div class="header">
      <div class="title-block">
        <h1><span>tiger-tla</span> vs. Instant-Start TLA+ Checkers</h1>
        <p>8-vCPU Linux (same machine) · 12 real-world tlaplus/Examples · median of 3 · 100% exact Java TLC parity</p>
      </div>
      <div class="badge">{badge_text}</div>
    </div>

    <div class="charts">
      <div class="panel">
        <h2>Total Wall Time (12 Real-World Models)</h2>
        <div class="hint">Lower is faster · Instant start · No external compile step</div>
        <div class="rows">
          {time_rows_html}
        </div>
        <div class="callout">
          <strong>{html.escape(tiger["speedup_str"])} geometric-mean speedup</strong> vs Java TLC{vs_rival} (and <strong>{html.escape(tiger["quick_str"])}</strong> vs {html.escape(tlc_quick)} on the Quick Suite).
        </div>
      </div>

      <div class="panel">
        <h2>Peak Memory Usage (RSS)</h2>
        <div class="hint">Lower is better · Same 12-model suite</div>
        <div class="rows">
          {ram_rows_html}
        </div>
        <div class="callout">
          {ram_callout}
        </div>
      </div>
    </div>

    <div class="footer">
      <span>*Java TLC completed 11/12 models (1 timeout). All other checkers completed 12/12 with exact state counts.</span>
      <strong>github.com/voiys/tiger-tla</strong>
    </div>
  </div>
</body>
</html>
"""


def find_chrome() -> str | None:
    candidates = [
        os.environ.get("CHROME_BIN"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome"),
        shutil.which("google-chrome-stable"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    ]
    for path in candidates:
        if path and Path(path).exists():
            return path
    return None


def render_png(chrome: str, html_str: str, out_png: Path, width: int, height: int) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html_str)
        tmp_path = Path(tmp.name)
    try:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                f"--window-size={width},{height}",
                f"--screenshot={out_png}",
                tmp_path.as_uri(),
            ],
            check=True,
            stderr=subprocess.DEVNULL,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def sync_docs_html(docs_dir: Path, data: dict, tag: str | None) -> None:
    tiger = data["tiger"]
    speedup = tiger["speedup_str"]
    speedup_ascii = speedup.replace("×", "x")
    peak_ram = tiger["suite2_ram_str"]

    stats_payload = {
        "release": tag,
        "speedup_vs_tlc": speedup,
        "quick_suite": tiger["quick_str"],
        "suite2_total": tiger["suite2_str"],
        "peak_ram": peak_ram,
    }
    (docs_dir / "stats.json").write_text(json.dumps(stats_payload, indent=2) + "\n", encoding="utf-8")

    index_path = docs_dir / "index.html"
    if not index_path.exists():
        return
    src = index_path.read_text(encoding="utf-8")
    src = re.sub(
        r'(<strong[^>]*id="stat-speedup"[^>]*>)[^<]*(</strong>)',
        rf"\g<1>{html.escape(speedup)}\g<2>",
        src,
    )
    src = re.sub(
        r'(<strong[^>]*id="stat-ram"[^>]*>)[^<]*(</strong>)',
        rf"\g<1>{html.escape(peak_ram)}\g<2>",
        src,
    )
    src = re.sub(
        r'(<meta name="description" content=")[^"]*(")',
        (
            r"\g<1>Try tiger-tla in your browser: the fastest drop-in TLA+ and PlusCal model "
            f"checker ({html.escape(speedup_ascii)} faster than Java TLC, #1 peak RAM at "
            f"{html.escape(peak_ram)}). Runs 100% locally via zero-import WebAssembly with no JVM or backend."
            r"\g<2>"
        ),
        src,
    )
    src = re.sub(
        r'(<meta property="og:description" content=")[^"]*(")',
        (
            r"\g<1>Check TLA+ and PlusCal specs in milliseconds right in your browser. "
            f"{html.escape(speedup_ascii)} faster than Java TLC, #1 lowest RAM ({html.escape(peak_ram)}), "
            r"single zero-dependency binary.\g<2>"
        ),
        src,
    )
    src = re.sub(
        r'(<meta name="twitter:description" content=")[^"]*(")',
        (
            r"\g<1>Try TLA+ &amp; PlusCal model checking live in WebAssembly. "
            f"{html.escape(speedup_ascii)} faster than Java TLC, zero JVM, instant start."
            r"\g<2>"
        ),
        src,
    )
    index_path.write_text(src, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=None, help="Optional release tag (e.g. v0.6.0)")
    parser.add_argument("--docs-dir", default="docs", help="Docs directory to update")
    parser.add_argument("--social", action="store_true", help="Also regenerate assets/social-preview.png & docs/og-image.png")
    parser.add_argument("--no-png", action="store_true", help="Only sync docs/stats.json and docs/index.html")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data = parse_readme_benchmarks(root / "README.md")
    docs_dir = (root / args.docs_dir).resolve()
    sync_docs_html(docs_dir, data, args.tag)
    print(f"Synced {docs_dir / 'index.html'} and {docs_dir / 'stats.json'} ({data['tiger']['speedup_str']}, {data['tiger']['suite2_ram_str']})")

    if args.no_png:
        return 0

    chrome = find_chrome()
    if not chrome:
        print("warning: Chrome/Chromium not found; skipped PNG rendering", file=sys.stderr)
        return 0

    bench_html = render_benchmark_card_html(data, args.tag)
    bench_png = root / "assets" / "benchmark-card.png"
    render_png(chrome, bench_html, bench_png, 1280, 720)
    print(f"Rendered {bench_png}")

    if args.social:
        mark_uri = (root / "assets" / "state-space-mark.png").resolve().as_uri()
        social_html = render_social_preview_html(mark_uri)
        social_png = root / "assets" / "social-preview.png"
        render_png(chrome, social_html, social_png, 1280, 640)
        shutil.copy2(social_png, docs_dir / "og-image.png")
        print(f"Rendered {social_png} and copied to {docs_dir / 'og-image.png'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
