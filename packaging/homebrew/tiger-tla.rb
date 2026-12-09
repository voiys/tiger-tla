class TigerTla < Formula
  desc "TLA+ and PlusCal model checker, compatible with TLC"
  homepage "https://github.com/voiys/tiger-tla"
  version "0.10.0"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.10.0/tiger-tla-aarch64-macos.tar.gz"
      sha256 "e94d1c7ef0bd74a8f9e6750024be8a07c0f893e7914e0daf7b61ffd936c9dca1"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.10.0/tiger-tla-x86_64-macos.tar.gz"
      sha256 "2bd09c64edc56da7ee12ff2c645cb6aa6da8a04c7f2de1ae2a0bc71d0757f2d7"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.10.0/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "6f5f0e109d4f1a04eba2728f4baf46d4b4c172c432ef5405ab63376a647cc560"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.10.0/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "a214399d8a6f5aeddfb704965ba894cf7890e0572901e29d33499c9345d43627"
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
