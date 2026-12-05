class TigerTla < Formula
  desc "Fastest drop-in TLA+ & PlusCal model checker (zero JVM, single binary)"
  homepage "https://github.com/voiys/tiger-tla"
  version "0.5.0"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.5.0/tiger-tla-aarch64-macos.tar.gz"
      sha256 "d9f57baf2237a8678236e66f22952828e0147601f421a4ed96527c910c1dfeb2"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.5.0/tiger-tla-x86_64-macos.tar.gz"
      sha256 "40835a3a00024882ec104f8d210463146b966b8fd53c6b1131b1b27b54cd0613"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.5.0/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "43d93510b6d79df9e191f9ebb4cb1c4fd1642262d47e0ac923d513d9f63bc314"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.5.0/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "3ff9b06f29655dea57c137629071689e5998623c3638f44980077a04d65038de"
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
