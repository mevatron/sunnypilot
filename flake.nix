{
  description = "Linux host tools for sunnypilot and offline Sienna replay";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs = { nixpkgs, ... }: {
    devShells = nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" ] (
      system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
      in
      {
        default = pkgs.mkShell {
          packages = with pkgs; [
            git
            git-lfs
            uv
            ruff
            ty
            pkg-config
            capnproto
            zstd
            # Standalone replay uses the cached scientific stack, not the device environment.
            (python3.withPackages (ps: [
              ps.numpy
              ps.scipy
              ps.zstandard
            ]))
          ];

          # The repo's pyproject.toml requires 3.12 for uv, unlike standalone replay.
          UV_PYTHON = "${pkgs.python312}/bin/python";
          UV_PYTHON_DOWNLOADS = "never";
        };
      }
    );
  };
}
