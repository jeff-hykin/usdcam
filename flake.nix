{
    description = "usdcam: render a USD stage offscreen (wgpu), with its CLI and what dtk flythrough pairs it with (ffmpeg, Blender)";

    inputs = {
        nixpkgs.url = "github:NixOS/nixpkgs/d233902339c02a9c334e7e593de68855ad26c4cb";
        rust-overlay = {
            url = "github:oxalica/rust-overlay";
            inputs.nixpkgs.follows = "nixpkgs";
        };
    };

    outputs = { self, nixpkgs, rust-overlay }:
        let
            systems = [ "aarch64-darwin" "x86_64-linux" "aarch64-linux" ];
            forAll = f: nixpkgs.lib.genAttrs systems (system: f (import nixpkgs { inherit system; overlays = [ rust-overlay.overlays.default ]; }));
        in
        {
            packages = forAll (pkgs:
                let
                    lib = pkgs.lib;
                    manifest = lib.importTOML ./Cargo.toml;
                    rust = pkgs.rust-bin.stable.${manifest.package.rust-version}.minimal;
                    platform = pkgs.makeRustPlatform { cargo = rust; rustc = rust; };
                    # The GPU driver is the one thing that must come from the machine: NixOS puts it in /run/opengl-driver,
                    # another Linux has the vendor's libraries in its own lib dir, linked here alone (not the whole dir).
                    hostDriver = pkgs.writeShellScript "usdcam-host-driver" ''
                        if [ -d /run/opengl-driver/lib ]; then
                            echo /run/opengl-driver/lib
                            exit 0
                        fi
                        dir="''${XDG_RUNTIME_DIR:-/tmp}/usdcam-host-driver-$(id -u)"
                        mkdir -p "$dir"
                        for lib_dir in /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib64 /usr/lib; do
                            for f in "$lib_dir"/libGLX_nvidia.so* "$lib_dir"/libEGL_nvidia.so* "$lib_dir"/libnvidia-*.so* "$lib_dir"/libcuda.so*; do
                                [ -e "$f" ] && ln -sf "$f" "$dir/"
                            done
                        done
                        echo "$dir"
                    '';
                    usdcam = platform.buildRustPackage {
                        pname = "usdcam";
                        version = manifest.package.version;
                        src = lib.cleanSourceWith {
                            src = ./.;
                            filter = path: type: !(lib.hasPrefix "target" (baseNameOf path)) && baseNameOf path != "flake.lock";
                        };
                        cargoLock = {
                            lockFile = ./Cargo.lock;
                            outputHashes = {
                                "bevy_gaussian_splatting-9.0.1" = "sha256-9QbhqUW9oHwLBf4bgi/vtEKmsrhTCLszMTFePwciyXk=";
                            };
                        };
                        buildFeatures = [ "cli" ];
                        cargoBuildFlags = [ "--bin" "usdcam" ];
                        doCheck = false;
                        nativeBuildInputs = [ pkgs.makeWrapper ];
                        postFixup = lib.optionalString pkgs.stdenv.isLinux ''
                            wrapProgram $out/bin/usdcam \
                                --run 'export LD_LIBRARY_PATH="$(${hostDriver})''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"' \
                                --prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath [ pkgs.vulkan-loader ]}
                        '';
                        meta.mainProgram = "usdcam";
                    };
                in
                {
                    default = usdcam;
                    inherit usdcam;
                    ffmpeg = pkgs.ffmpeg;
                    blender = pkgs.blender;
                });
        };
}
