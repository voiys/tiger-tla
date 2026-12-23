class TigerTla < Formula
  desc "TLA+ and PlusCal model checker, compatible with TLC"
  homepage "https://github.com/voiys/tiger-tla"
  version "0.17.0"
  license :cannot_represent

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.17.0/tiger-tla-aarch64-macos.tar.gz"
      sha256 "819d933a52fe7af36bcc5be6dabb2e032141b96e430538700b42eac09c5300d1"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.17.0/tiger-tla-x86_64-macos.tar.gz"
      sha256 "a31417b24f533d36b5bb44b28b77d47757b4f7b46fc82d772a6489284bd34f9f"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.17.0/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "80cdb64bbd1b87d3353dd86dc34d85b87d85330812848c003e0afaa6fb7bc28b"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.17.0/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "306e53d886a59e9e9a3b226612fd2fdeaa09ed536534ac64d85046f3d82d27d1"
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
    lib.install Dir["lib/libtiger_tla*.dylib", "lib/libtiger_tla*.so*"]
    (lib/"pkgconfig").install "lib/pkgconfig/tiger_tla.pc" if File.exist?("lib/pkgconfig/tiger_tla.pc")
    include.install "include/tiger_tla.h" if File.exist?("include/tiger_tla.h")
    include.install "include/tiger_tla.hpp" if File.exist?("include/tiger_tla.hpp")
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
