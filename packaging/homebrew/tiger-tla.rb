class TigerTla < Formula
  desc "TLA+ and PlusCal model checker, compatible with TLC"
  homepage "https://github.com/voiys/tiger-tla"
  version "0.11.0"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.11.0/tiger-tla-aarch64-macos.tar.gz"
      sha256 "8238bc75b55c8fd778c635b34bc90762c0a4d6449865feaad394948162b50293"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.11.0/tiger-tla-x86_64-macos.tar.gz"
      sha256 "2e02c628e463856df7f3c0ac899eb5024155026e1be8fe091e81a23e3de048aa"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.11.0/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "2302f315b37ea33df6ff334bb4d8523fe582f85c3f39f236f70ad6288254bfef"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.11.0/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "7a3ef790718c425383b037f41e7f5751a9d99b394fecce8d4c6c310cfbec35ec"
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
    assert_match "tiger-tla", shell_output("#{bin}/ttla --version")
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
    assert_match "4 distinct states", shell_output("#{bin}/ttla -workers 1 #{testpath}/Smoke.tla")
  end
end
