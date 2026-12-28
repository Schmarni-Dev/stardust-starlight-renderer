{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      forAllSystems = f: nixpkgs.lib.genAttrs
        [ "x86_64-linux" "aarch64-linux" ]
        (system: f nixpkgs.legacyPackages.${system});
    in {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          nativeBuildInputs = with pkgs; [
            cargo rustc rustfmt clippy rust-analyzer
            pkg-config cmake shaderc
          ];

          buildInputs = with pkgs; [
            openxr-loader
            vulkan-loader
            vulkan-headers
            vulkan-validation-layers
          ];

          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath (with pkgs; [
            openxr-loader
            vulkan-loader
						shaderc
						# thanks steamvr, very cool (i think this is steamvr)
						libGL
						libuuid
          ]);

					SHADERC_LIB_DIR = "${pkgs.lib.getLib pkgs.shaderc}/lib";
          VK_LAYER_PATH = "${pkgs.vulkan-validation-layers}/share/vulkan/explicit_layer.d";
          RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
        };
      });
    };
}
