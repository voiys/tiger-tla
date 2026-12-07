class TigerTla < Formula
  desc "TLA+ and PlusCal model checker, compatible with TLC"
  homepage "https://github.com/voiys/tiger-tla"
  version "0.7.0"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.7.0/tiger-tla-aarch64-macos.tar.gz"
      sha256 "a6aeb003a2c022773058e624b701aa83cee2e87aba1b5d8e819f01a03d0d6fe8"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.7.0/tiger-tla-x86_64-macos.tar.gz"
      sha256 "45c4ac3a1403ebdecca5eaf5933297e3b874f79fcb0f6baca18a83fa4af8b760"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.7.0/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "8d95792d69f96383238982d6932d1223c5ae3576d4cdd949bdb7efcc770283f9"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.7.0/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "bfe7f0a4a930c26f688f1d96c85ed743e76440d47a0d3a9583c37bbe9b981de6"
    end
  end

  def install
    bin.install "tiger-tla"
    lib.install "lib/libtiger_tla.a" if File.exist?("lib/libtiger_tla.a")
    include.install "include/tiger_tla.h" if File.exist?("include/tiger_tla.h")
  end

  test do
    assert_match "tiger-tla", shell_output("#{bin}/tiger-tla --version")
    (testpath/"Smoke.tla").write <<~TLA
      ---- MODULE Smoke ----
      EXTENDS Naturals
      VARIABLE x
      Init == x = 0
      Next == x < 3 /\\ x' = x + 1
      Inv == x <= 3
      ====
    TLA
    (testpath/"Smoke.cfg").write <<~CFG
      INIT Init
      NEXT Next
      INVARIANT Inv
      CHECK_DEADLOCK FALSE
    CFG
    assert_match "4 distinct states", shell_output("#{bin}/tiger-tla -workers 1 #{testpath}/Smoke.tla")
  end
end
