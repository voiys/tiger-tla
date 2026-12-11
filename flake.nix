{
  description = "tiger-tla, a TLA+ and PlusCal model checker";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      version = "0.11.0";
      sources = {
        aarch64-darwin = {
          asset = "tiger-tla-aarch64-macos";
          sha256 = "sha256-gji8dbVcj9d4xjWzS8kHYsCk1kSYZf6q05SUgWK1ApM=";
        };
        x86_64-darwin = {
          asset = "tiger-tla-x86_64-macos";
          sha256 = "sha256-LgLGKORjhW3388CsiZ61AkFVAm4b6P4JHoGiPj3gSKo=";
        };
        x86_64-linux = {
          asset = "tiger-tla-x86_64-linux-musl";
          sha256 = "sha256-ej73kHGMQlODsDf0Hn9XUanZmzlP7M6NTGwxDPvsNew=";
        };
        aarch64-linux = {
          asset = "tiger-tla-aarch64-linux-musl";
          sha256 = "sha256-IwLzFbN+oz32/zNLtNhSP+WC+Fw/OfI29wrWKIJUv+8=";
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
              if [ -f lib/libtiger_tla.a ]; then
                install -Dm644 lib/libtiger_tla.a "$out/lib/libtiger_tla.a"
              fi
              if [ -f include/tiger_tla.h ]; then
                install -Dm644 include/tiger_tla.h "$out/include/tiger_tla.h"
              fi
              runHook postInstall
            '';

            meta = with pkgs.lib; {
              description = "TLA+ and PlusCal model checker, compatible with TLC";
              homepage = "https://github.com/voiys/tiger-tla";
              license = licenses.mit;
              mainProgram = "ttla";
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
