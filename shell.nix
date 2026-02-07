# Fallback for users without flakes enabled
# Prefer using `nix develop` with flakes instead

{ pkgs ? import <nixpkgs> { config.allowUnfree = true; } }:

let
  runtimeLibs = with pkgs; [
    libsndfile
    ffmpeg
    portaudio
    stdenv.cc.cc.lib
  ];

  pythonEnv = pkgs.python311.withPackages (ps: with ps; [
    typer
    rich
    numpy
    librosa
    soundfile
    torch
    torchaudio
    pytest
    black
    ruff
    hatchling
    pip
  ]);

in pkgs.mkShell {
  packages = [
    pythonEnv
    pkgs.libsndfile
    pkgs.ffmpeg
    pkgs.portaudio
  ];

  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath runtimeLibs;

  shellHook = ''
    echo "Neural Sampler development environment (non-flake)"
    echo "Python: $(python --version)"

    # Add current directory to PYTHONPATH for editable development
    export PYTHONPATH="$PWD:$PYTHONPATH"

    # Create CLI wrapper function
    neural-sampler() {
      python -m neural_sampler.main "$@"
    }
    export -f neural-sampler

    echo ""
    echo "Run 'neural-sampler --help' to get started"
  '';
}
