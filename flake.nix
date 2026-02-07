{
  description = "Scronchler - Neural audio synthesizer using VAE";

  inputs = {
    # Use unstable for latest ROCm/PyTorch support
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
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
          rocmPackages.clr  # ROCm runtime
        ];

        # Python environment with all dependencies
        pythonEnv = pkgs.python311.withPackages (ps: with ps; [
          # Core dependencies
          typer
          rich
          numpy
          librosa
          soundfile
          # ML dependencies with ROCm GPU support
          torchWithRocm
          torchaudio
          # Dev dependencies
          pytest
          black
          ruff
          # Build dependencies
          hatchling
          pip
        ]);

        # The scronchler package
        scronchler = pkgs.python311Packages.buildPythonApplication {
          pname = "scronchler";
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
            torchWithRocm
            torchaudio
          ];

          # Runtime library path for soundfile
          makeWrapperArgs = [
            "--prefix" "LD_LIBRARY_PATH" ":" (pkgs.lib.makeLibraryPath runtimeLibs)
          ];

          meta = with pkgs.lib; {
            description = "Scronchler - Neural audio synthesizer using VAE";
            license = licenses.mit;
            mainProgram = "scronchler";
          };
        };

      in {
        packages = {
          default = scronchler;
          inherit scronchler;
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
            echo "Scronchler development environment"
            echo "Python: $(python --version)"

            # Save the library path to a safe variable
            export SCRONCHLER_LIB_PATH="${pkgs.lib.makeLibraryPath runtimeLibs}"

            # Add current directory to PYTHONPATH
            export PYTHONPATH="$PWD:$PYTHONPATH"

            # ROCm setup for AMD GPUs (Strix Halo = gfx1151)
            export HSA_OVERRIDE_GFX_VERSION="11.5.1"

            # Wrapper to apply libs only to this command
            scronchler() {
              LD_LIBRARY_PATH="$SCRONCHLER_LIB_PATH" python -m neural_sampler.main "$@"
            }
            export -f scronchler

            echo ""
            if python -c "import torch; print('GPU available:', torch.cuda.is_available())" 2>/dev/null; then
              :
            fi
            echo "Run 'scronchler --help' to get started"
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
              scronchler() { python -m neural_sampler.main "$@"; }
              export -f scronchler
            '';
          };
        };

        # Overlay for NixOS module consumption
        overlays.default = final: prev: {
          scronchler = scronchler;
        };
      }
    ) // {
      # System-independent overlay
      overlays.default = final: prev: {
        scronchler = self.packages.${prev.system}.scronchler;
      };
    };
}
