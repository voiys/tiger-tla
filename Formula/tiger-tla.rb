class TigerTla < Formula
  desc "TLA+ and PlusCal model checker, compatible with TLC"
  homepage "https://github.com/voiys/tiger-tla"
  version "0.16.0"
  license :cannot_represent

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.16.0/tiger-tla-aarch64-macos.tar.gz"
      sha256 "832ddcc9d5fef94b95fcbb1e4462eab767dea75cf9dffbe664c0dea0eeb4aa1f"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.16.0/tiger-tla-x86_64-macos.tar.gz"
      sha256 "50d70e45a69b8745deacf358142b3ecefac79f343933d3c5ddb4ff15b43ceaa9"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.16.0/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "c770b7e68fcc8d13454c63daadbfee584e7ef564fa2dea578160c717cfb67374"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.16.0/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "37dfc87f4cc655f3413c80595b76adea8e50dfe780573e3bd249ee9e87898292"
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
