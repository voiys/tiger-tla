class TigerTla < Formula
  desc "TLA+ and PlusCal model checker, compatible with TLC"
  homepage "https://github.com/voiys/tiger-tla"
  version "0.15.0"
  license :cannot_represent

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.15.0/tiger-tla-aarch64-macos.tar.gz"
      sha256 "a147228e23a7554cbcb60183f179c89fde3ba1915fc85a8939c4d051ce4f9446"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.15.0/tiger-tla-x86_64-macos.tar.gz"
      sha256 "d479814723057e241a4ca7d0b366b242d8c84f6d6d6c8bb3eee2e2318654a081"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.15.0/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "5e684efe8a83c35edc2148871d170b16731d9a444ea4ba612f9997bf5226969d"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.15.0/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "59f773e9b09fca980666da8c1368038d8928b36a82c19c5c515c2edd47a72ab9"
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
