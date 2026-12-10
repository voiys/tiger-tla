class TigerTla < Formula
  desc "TLA+ and PlusCal model checker, compatible with TLC"
  homepage "https://github.com/voiys/tiger-tla"
  version "0.10.1"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.10.1/tiger-tla-aarch64-macos.tar.gz"
      sha256 "b013888b66bf9d2d15db50228573c63e719393676145bbb8a5d414363e36f953"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.10.1/tiger-tla-x86_64-macos.tar.gz"
      sha256 "4a931b14aa41cf08446fb1a2ca2b2cdb3d8c09414df8fd51f18cc2b5684a8f8f"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.10.1/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "ecfee2597778395c06d3dcb7db2c13bbba244c7fe71bd52079947389eb95fd25"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.10.1/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "c4ea145760024af2b173ba3856acca102a209b2bc4aa61a6f052940a1bc516df"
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
