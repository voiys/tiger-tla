class TigerTla < Formula
  desc "TLA+ and PlusCal model checker, compatible with TLC"
  homepage "https://github.com/voiys/tiger-tla"
  version "0.8.0"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.8.0/tiger-tla-aarch64-macos.tar.gz"
      sha256 "1630159f58d7892a8eb8420576e0db4c11c942cabe2942929b93117049eeb012"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.8.0/tiger-tla-x86_64-macos.tar.gz"
      sha256 "8f5c2175988e8634e242721b875bcce7e43f988eab919bfc7ce7d5fab5c8c5c8"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/voiys/tiger-tla/releases/download/v0.8.0/tiger-tla-aarch64-linux-musl.tar.gz"
      sha256 "d406b3d7a986fbcca34d64b6622428a2041639eb42a73bb6aa0a0321ea685a62"
    else
      url "https://github.com/voiys/tiger-tla/releases/download/v0.8.0/tiger-tla-x86_64-linux-musl.tar.gz"
      sha256 "7699729cd757c4f514392fe56dd3c7069d39aad6ecbcfd37467fc8a0e2367323"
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
