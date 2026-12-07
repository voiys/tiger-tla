{
  description = "tiger-tla — The fastest drop-in TLA+ & PlusCal model checker";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      version = "0.6.0";
      sources = {
        aarch64-darwin = {
          asset = "tiger-tla-aarch64-macos";
          sha256 = "sha256-2fV7ryI3qGeCNuZvIpUoKOAUdgH0IaTtllJ8kQwd/rI=";
        };
        x86_64-darwin = {
          asset = "tiger-tla-x86_64-macos";
          sha256 = "sha256-QINaOgACSILsEE+NIQRjFGuWa4/VPGsRMbGye1TNBhM=";
        };
        x86_64-linux = {
          asset = "tiger-tla-x86_64-linux-musl";
          sha256 = "sha256-P/mwbyllXepXwTdikHFonlmYYjw2OPRJgAd6BNZQON4=";
        };
        aarch64-linux = {
          asset = "tiger-tla-aarch64-linux-musl";
          sha256 = "sha256-Q9k1ELbXnfnhkfnrtMscT9FkImLUfgrJI9UT2fY7wxQ=";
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
              install -Dm755 tiger-tla "$out/bin/tiger-tla"
              if [ -f lib/libtiger_tla.a ]; then
                install -Dm644 lib/libtiger_tla.a "$out/lib/libtiger_tla.a"
              fi
              if [ -f include/tiger_tla.h ]; then
                install -Dm644 include/tiger_tla.h "$out/include/tiger_tla.h"
              fi
              runHook postInstall
            '';

            meta = with pkgs.lib; {
              description = "Fastest drop-in TLA+ & PlusCal model checker";
              homepage = "https://github.com/voiys/tiger-tla";
              license = licenses.mit;
              mainProgram = "tiger-tla";
              platforms = builtins.attrNames sources;
            };
          };
          default = self.packages.${system}.tiger-tla;
        });

      apps = forAllSystems (system: {
        default = {
          type = "app";
          program = "${self.packages.${system}.tiger-tla}/bin/tiger-tla";
        };
      });
    };
}
