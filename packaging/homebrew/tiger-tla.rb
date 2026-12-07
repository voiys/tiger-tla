class TigerTla < Formula
  desc "Fastest drop-in TLA+ & PlusCal model checker (zero JVM, single binary)"
  homepage "https://github.com/voiys/tiger-tla"
  version "0.6.0"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.6.0/tiger-tla-aarch64-macos.tar.gz"
      sha256 "c0ccedfbeafd9b52bf6b5ad4addeef025dc28a75cf065831191780ff228e3cfb"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.6.0/tiger-tla-x86_64-macos.tar.gz"
      sha256 "cebfd95d8be51413db20d2add1811a44b852b13883d7e2a30df0692b87a88fa3"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.6.0/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "89e7d4da355f43accd30e00ee70c3179e0f33ecf6dd4b10a5dd814e3345ad2bf"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.6.0/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "4a4658827dfad5222b538917d95edc91b77aa16223f1f74c52eac1f4b3c509a6"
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
