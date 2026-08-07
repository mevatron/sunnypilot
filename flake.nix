{
  description = "Nix development environment for sunnypilot tools";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      supportedSystems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;
    in
    {
      devShells = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
        in
        {
          default = pkgs.mkShell {
            packages = with pkgs; [
              cacert
              curl
              git
              pkg-config
              python312
              stdenv.cc
              uv
              zeromq
            ];

            SSL_CERT_FILE = "${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt";
            UV_PYTHON = "${pkgs.python312}/bin/python";
            UV_PYTHON_DOWNLOADS = "never";

            QT_PLUGIN_PATH = nixpkgs.lib.concatStringsSep ":" [
              "${pkgs.qt5.qtbase.bin}/lib/qt-${pkgs.qt5.qtbase.version}/plugins"
              "${pkgs.qt5.qtwayland.bin}/lib/qt-${pkgs.qt5.qtbase.version}/plugins"
            ];

            LD_LIBRARY_PATH = nixpkgs.lib.makeLibraryPath (with pkgs; [
              curl
              elfutils
              libGL
              libusb1
              openssl
              portaudio
              qt5.qtbase
              qt5.qtsvg
              qt5.qtwebsockets
              qt5.qtx11extras
              qt5.qtwayland
              stdenv.cc.cc.lib
              libxcb
              zeromq
              zlib
            ]);

            shellHook = ''
              export UV_CACHE_DIR="''${UV_CACHE_DIR:-$PWD/.uv-cache}"
              if ! .venv/bin/python -c 'import importlib.metadata as m; m.distribution("capnproto"); m.distribution("json11"); m.distribution("pytest")' 2>/dev/null; then
                uv sync --frozen --extra testing
              fi

              if [[ -x tools/build_native_extensions.sh ]]; then
                tools/build_native_extensions.sh
              fi

              if [[ -d .venv ]]; then
                export VIRTUAL_ENV="$PWD/.venv"
                export PATH="$VIRTUAL_ENV/bin:$PATH"
              fi
            '';
          };
        });
    };
}
