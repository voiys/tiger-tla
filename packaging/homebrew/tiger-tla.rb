class TigerTla < Formula
  desc "TLA+ and PlusCal model checker, compatible with TLC"
  homepage "https://github.com/voiys/tiger-tla"
  version "0.11.1"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.11.1/tiger-tla-aarch64-macos.tar.gz"
      sha256 "8182a08b8d2685c5ce87fce45ae6cfbc1f3cfc049e91f296b05e65dd42a0693b"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.11.1/tiger-tla-x86_64-macos.tar.gz"
      sha256 "4c62c36cc459d97742b08be49df85114e3ef646ec3b06c1ace02d7a28eac2ac2"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.11.1/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "d46bbc8e1755b6bd937342c365b5f768cf3d6d6d1a8dd8717b1cf2864621405b"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.11.1/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "01f323fe9fdb1f132101cbbc0f57a3b85f5e4fd22de1be8b5c5b3a9758a72a66"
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
