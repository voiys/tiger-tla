#!/usr/bin/env python3
"""Update packaging/homebrew/tiger-tla.rb and flake.nix from a release SHA256SUMS.txt."""

import base64
import re
import sys
import urllib.request
from pathlib import Path


def hex_to_sri(hex_digest: str) -> str:
    raw = bytes.fromhex(hex_digest)
    return "sha256-" + base64.b64encode(raw).decode("ascii")


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: gen_homebrew_formula.py <version-tag, e.g. v0.5.0> [SHA256SUMS.txt]", file=sys.stderr)
        return 2

    tag = sys.argv[1]
    ver = tag.lstrip("v")
    if len(sys.argv) >= 3:
        text = Path(sys.argv[2]).read_text(encoding="utf-8")
    else:
        url = f"https://github.com/voiys/tiger-tla/releases/download/{tag}/SHA256SUMS.txt"
        with urllib.request.urlopen(url) as resp:
            text = resp.read().decode("utf-8")

    sums: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            sums[parts[1]] = parts[0]

    required = [
        "tiger-tla-aarch64-macos.tar.gz",
        "tiger-tla-x86_64-macos.tar.gz",
        "tiger-tla-aarch64-linux-musl.tar.gz",
        "tiger-tla-x86_64-linux-musl.tar.gz",
    ]
    for name in required:
        if name not in sums:
            print(f"error: missing {name} in SHA256SUMS.txt", file=sys.stderr)
            return 1

    root = Path(__file__).resolve().parent.parent
    formula = f'''class TigerTla < Formula
  desc "TLA+ and PlusCal model checker, compatible with TLC"
  homepage "https://github.com/voiys/tiger-tla"
  version "{ver}"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/{tag}/tiger-tla-aarch64-macos.tar.gz"
      sha256 "{sums["tiger-tla-aarch64-macos.tar.gz"]}"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/{tag}/tiger-tla-x86_64-macos.tar.gz"
      sha256 "{sums["tiger-tla-x86_64-macos.tar.gz"]}"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/{tag}/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "{sums["tiger-tla-aarch64-linux-musl.tar.gz"]}"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/{tag}/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "{sums["tiger-tla-x86_64-linux-musl.tar.gz"]}"
    end
  end

  def install
    if File.exist?("ttla")
      bin.install "ttla"
    else
      bin.install "tiger-tla" => "ttla"
    end
    bin.install_symlink "ttla" => "tiger-tla"
    lib.install "lib/libtiger_tla.a" if File.exist?("lib/libtiger_tla.a")
    include.install "include/tiger_tla.h" if File.exist?("include/tiger_tla.h")
  end

  test do
    assert_match "tiger-tla", shell_output("#{{bin}}/ttla --version")
    assert_match "tiger-tla", shell_output("#{{bin}}/tiger-tla --version")
    (testpath/"Smoke.tla").write <<~TLA
      ---- MODULE Smoke ----
      EXTENDS Naturals
      VARIABLE x
      Init == x = 0
      Next == x < 3 /\\\\ x' = x + 1
      Inv == x <= 3
      ====
    TLA
    (testpath/"Smoke.cfg").write <<~CFG
      INIT Init
      NEXT Next
      INVARIANT Inv
      CHECK_DEADLOCK FALSE
    CFG
    assert_match "4 distinct states", shell_output("#{{bin}}/ttla -workers 1 #{{testpath}}/Smoke.tla")
  end
end
'''
    (root / "packaging" / "homebrew" / "tiger-tla.rb").write_text(formula, encoding="utf-8")

    flake_path = root / "flake.nix"
    if flake_path.exists():
        flake = flake_path.read_text(encoding="utf-8")
        flake = re.sub(r'version = "[^"]+";', f'version = "{ver}";', flake, count=1)
        mapping = [
            ("tiger-tla-aarch64-macos", sums["tiger-tla-aarch64-macos.tar.gz"]),
            ("tiger-tla-x86_64-macos", sums["tiger-tla-x86_64-macos.tar.gz"]),
            ("tiger-tla-x86_64-linux-musl", sums["tiger-tla-x86_64-linux-musl.tar.gz"]),
            ("tiger-tla-aarch64-linux-musl", sums["tiger-tla-aarch64-linux-musl.tar.gz"]),
        ]
        for asset, hex_sum in mapping:
            sri = hex_to_sri(hex_sum)
            flake = re.sub(
                rf'(asset = "{re.escape(asset)}";\s*sha256 = )"[^"]+";',
                rf'\1"{sri}";',
                flake,
            )
        flake_path.write_text(flake, encoding="utf-8")

    print(f"Updated packaging/homebrew/tiger-tla.rb and flake.nix for {tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
