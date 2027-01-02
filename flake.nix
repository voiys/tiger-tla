{
  description = "tiger-tla, a TLA+ and PlusCal model checker";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      version = "0.20.0";
      sources = {
        aarch64-darwin = {
          asset = "tiger-tla-aarch64-macos";
          sha256 = "sha256-68evhdOGZuEUr3bcw7IGzukxctZhVGCYJ9CvJaMLzi4=";
        };
        x86_64-darwin = {
          asset = "tiger-tla-x86_64-macos";
          sha256 = "sha256-WhxSIeOIx3duCa7Mq9NT+ks1+VgxJtkrcNY1yMq72v4=";
        };
        x86_64-linux = {
          asset = "tiger-tla-x86_64-linux-musl";
          sha256 = "sha256-SqMpsuV/31KMT1CKDmkvqTjIoDHe2d8gja+42XDY2og=";
        };
        aarch64-linux = {
          asset = "tiger-tla-aarch64-linux-musl";
          sha256 = "sha256-9PY461dfwD7AWEeE7IJbn56naz4WKFmy/XjcqR+3EME=";
        };
      };
      forAllSystems = f: nixpkgs.lib.genAttrs (builtins.attrNames sources) (system: f system);
    in
    {
      packages = forAllSystems (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          srcInfo = sources.${system};
        in
        {
          tiger-tla = pkgs.stdenvNoCC.mkDerivation {
            pname = "tiger-tla";
            inherit version;

            src = pkgs.fetchurl {
              url = "https://github.com/voiys/tiger-tla/releases/download/v${version}/${srcInfo.asset}.tar.gz";
              hash = srcInfo.sha256;
            };

            sourceRoot = srcInfo.asset;
            dontBuild = true;
            dontFixup = true;

            installPhase = ''
              runHook preInstall
              if [ -f ttla ]; then
                install -Dm755 ttla "$out/bin/ttla"
              else
                install -Dm755 tiger-tla "$out/bin/ttla"
              fi
              ln -s ttla "$out/bin/tiger-tla"
              install -Dm644 lib/libtiger_tla.a "$out/lib/libtiger_tla.a"
              install -Dm644 include/tiger_tla.h "$out/include/tiger_tla.h"
              if [ -f include/tiger_tla.hpp ]; then
                install -Dm644 include/tiger_tla.hpp "$out/include/tiger_tla.hpp"
              fi
              if [ -f lib/pkgconfig/tiger_tla.pc ]; then
                install -Dm644 lib/pkgconfig/tiger_tla.pc "$out/lib/pkgconfig/tiger_tla.pc"
              fi
              for so in lib/libtiger_tla*.dylib lib/libtiger_tla*.so*; do
                if [ -e "$so" ]; then
                  cp -a "$so" "$out/lib/"
                fi
              done
              runHook postInstall
            '';

            meta = with pkgs.lib; {
              description = "TLA+ and PlusCal model checker, compatible with TLC";
              homepage = "https://github.com/voiys/tiger-tla";
              license = {
                fullName = "MIT + No Capture License (MITNC-1.1)";
                shortName = "MITNC-1.1";
                spdxId = "LicenseRef-MITNC-1.1";
                url = "https://github.com/voiys/tiger-tla/blob/main/LICENSE";
                free = false;
                redistributable = true;
              };
              mainProgram = "ttla";
              platforms = builtins.attrNames sources;
            };
          };
          sdk = pkgs.stdenvNoCC.mkDerivation {
            pname = "libtiger_tla";
            inherit version;

            src = pkgs.fetchurl {
              url = "https://github.com/voiys/tiger-tla/releases/download/v${version}/${srcInfo.asset}.tar.gz";
              hash = srcInfo.sha256;
            };

            sourceRoot = srcInfo.asset;
            dontBuild = true;
            dontFixup = true;

            installPhase = ''
              runHook preInstall
              install -Dm644 lib/libtiger_tla.a "$out/lib/libtiger_tla.a"
              install -Dm644 include/tiger_tla.h "$out/include/tiger_tla.h"
              if [ -f include/tiger_tla.hpp ]; then
                install -Dm644 include/tiger_tla.hpp "$out/include/tiger_tla.hpp"
              fi
              if [ -f lib/pkgconfig/tiger_tla.pc ]; then
                install -Dm644 lib/pkgconfig/tiger_tla.pc "$out/lib/pkgconfig/tiger_tla.pc"
              fi
              for so in lib/libtiger_tla*.dylib lib/libtiger_tla*.so*; do
                if [ -e "$so" ]; then
                  cp -a "$so" "$out/lib/"
                fi
              done
              runHook postInstall
            '';

            meta = with pkgs.lib; {
              description = "Embeddable C/Zig library for TLA+ model checking and trace validation";
              homepage = "https://github.com/voiys/tiger-tla";
              license = {
                fullName = "MIT + No Capture License (MITNC-1.1)";
                shortName = "MITNC-1.1";
                spdxId = "LicenseRef-MITNC-1.1";
                url = "https://github.com/voiys/tiger-tla/blob/main/LICENSE";
                free = false;
                redistributable = true;
              };
              platforms = builtins.attrNames sources;
            };
          };
          default = self.packages.${system}.tiger-tla;
        });

      apps = forAllSystems (system: {
        default = {
          type = "app";
          program = "${self.packages.${system}.tiger-tla}/bin/ttla";
        };
      });
    };
}
