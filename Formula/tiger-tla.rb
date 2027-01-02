class TigerTla < Formula
  desc "TLA+ and PlusCal model checker, compatible with TLC"
  homepage "https://github.com/voiys/tiger-tla"
  version "0.20.0"
  license :cannot_represent

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.20.0/tiger-tla-aarch64-macos.tar.gz"
      sha256 "ebc7af85d38666e114af76dcc3b206cee93172d66154609827d0af25a30bce2e"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.20.0/tiger-tla-x86_64-macos.tar.gz"
      sha256 "5a1c5221e388c7776e09aeccabd353fa4b35f9583126d92b70d635c8cabbdafe"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.20.0/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "f4f638eb575fc03ec0584784ec825b9f9ea76b3e162859b2fd78dca91fb710c1"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.20.0/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "4aa329b2e57fdf528c4f508a0e692fa938c8a031ded9df208dafb8d970d8da88"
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
