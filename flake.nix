{
  description = "Neural Audio Synthesizer - VAE-based audio sample generation";

  inputs = {
    # Pin to a known working revision (2025-01-15)
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-24.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };

        # Libraries needed at runtime
        runtimeLibs = with pkgs; [
          libsndfile
          ffmpeg
          portaudio
          stdenv.cc.cc.lib  # libstdc++ for pip packages
        ];

        # Python environment with all dependencies
        pythonEnv = pkgs.python311.withPackages (ps: with ps; [
          # Core dependencies
          typer
          rich
          numpy
          librosa
          soundfile
          # ML dependencies (CPU-only)
          torch
          torchaudio
          # Dev dependencies
          pytest
          black
          ruff
          # Build dependencies
          hatchling
          pip
        ]);

        # The neural-sampler package
        neural-sampler = pkgs.python311Packages.buildPythonApplication {
          pname = "neural-sampler";
          version = "0.1.0";
          format = "pyproject";

          src = ./.;

          nativeBuildInputs = with pkgs.python311Packages; [
            hatchling
          ];

          propagatedBuildInputs = with pkgs.python311Packages; [
            typer
            rich
            numpy
            librosa
            soundfile
            torch
            torchaudio
          ];

          # Runtime library path for soundfile
          makeWrapperArgs = [
            "--prefix" "LD_LIBRARY_PATH" ":" (pkgs.lib.makeLibraryPath runtimeLibs)
          ];

          meta = with pkgs.lib; {
            description = "Neural Audio Synthesizer - Generate audio samples using VAE";
            license = licenses.mit;
            mainProgram = "neural-sampler";
          };
        };

      in {
        packages = {
          default = neural-sampler;
          inherit neural-sampler;
        };

        devShells = {
          # Full development environment
          default = pkgs.mkShell {
            packages = [
              pythonEnv
              pkgs.libsndfile
              pkgs.ffmpeg
              pkgs.portaudio
            ];

            shellHook = ''
            echo "Neural Sampler development environment"
            echo "Python: $(python --version)"

            # 1. Save the library path to a safe variable (doesn't break system tools)
            export NEURAL_LIB_PATH="${pkgs.lib.makeLibraryPath runtimeLibs}"

            # Add current directory to PYTHONPATH
            export PYTHONPATH="$PWD:$PYTHONPATH"

            # 2. Update the wrapper to apply the libs ONLY to this command
            neural-sampler() {
              LD_LIBRARY_PATH="$NEURAL_LIB_PATH" python -m neural_sampler.main "$@"
            }
            export -f neural-sampler

            # 3. Optional: Alias python to use the libs too, if you want
            # alias python='LD_LIBRARY_PATH="$NEURAL_LIB_PATH" python'

            echo ""
            echo "Run 'neural-sampler --help' to get started"
          '';

          };

          # Minimal CI environment
          ci = pkgs.mkShell {
            packages = [
              pythonEnv
              pkgs.libsndfile
            ];

            env = {
              LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.libsndfile ];
            };

            shellHook = ''
              export PYTHONPATH="$PWD:$PYTHONPATH"
              neural-sampler() { python -m neural_sampler.main "$@"; }
              export -f neural-sampler
            '';
          };
        };

        # Overlay for NixOS module consumption
        overlays.default = final: prev: {
          neural-sampler = neural-sampler;
        };
      }
    ) // {
      # System-independent overlay
      overlays.default = final: prev: {
        neural-sampler = self.packages.${prev.system}.neural-sampler;
      };
    };
}
