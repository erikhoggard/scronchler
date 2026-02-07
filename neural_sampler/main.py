#!/usr/bin/env python3
"""Neural Audio Synthesizer CLI.

A command-line tool for training VAE models on audio samples and generating new variations.
"""

import typer
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from rich.console import Console
from rich.progress import Progress, TextColumn, BarColumn, TaskProgressColumn

from . import audio_utils
from .data_loader import create_dataloader
from .model import VAE
from .train_utils import Trainer, load_model

app = typer.Typer(
    name="neural-sampler",
    help="Neural Audio Synthesizer - Generate new audio samples using VAE",
    add_completion=False,
)
console = Console()


@app.command()
def preprocess(
    input_dir: Path = typer.Option(
        ..., "--input-dir", "-i",
        help="Directory containing input .wav files",
        exists=True,
        file_okay=False,
        dir_okay=True,
    ),
    output_dir: Path = typer.Option(
        ..., "--output-dir", "-o",
        help="Directory to save preprocessed spectrograms",
    ),
    augment: bool = typer.Option(
        False, "--augment", "-a",
        help="Generate augmented variations of each sample",
    ),
    max_duration: float = typer.Option(
        2.0, "--max-duration",
        help="Maximum sample duration in seconds (samples are padded/trimmed to this length)",
    ),
):
    """Preprocess audio files into spectrograms for training.

    Converts .wav files to log-mel spectrograms, standardizing sample rate
    and duration. Optionally generates augmented variations.
    """
    import json

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all wav files
    wav_files = list(input_dir.glob("*.wav"))

    if not wav_files:
        console.print(f"[red]No .wav files found in {input_dir}[/red]")
        raise typer.Exit(1)

    console.print(f"[bold blue]Preprocessing {len(wav_files)} audio files...[/bold blue]")
    console.print(f"[dim]Max duration: {max_duration}s[/dim]")
    if augment:
        console.print("[dim]Augmentation enabled: 5x samples will be generated[/dim]")
    console.print()

    processed_count = 0
    error_count = 0

    with Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:

        task = progress.add_task("Processing files...", total=len(wav_files))

        for wav_file in wav_files:
            try:
                # Load and standardize audio with configurable duration
                audio = audio_utils.load_and_standardize(wav_file, max_duration)
                base_name = wav_file.stem

                # Process original
                spec = audio_utils.audio_to_mel_spectrogram(audio)
                np.save(output_dir / f"{base_name}.npy", spec)
                processed_count += 1

                # Process augmentations
                if augment:
                    for suffix, aug_audio in audio_utils.augment_audio(audio, max_duration):
                        aug_spec = audio_utils.audio_to_mel_spectrogram(aug_audio)
                        np.save(output_dir / f"{base_name}{suffix}.npy", aug_spec)
                        processed_count += 1

            except Exception as e:
                console.print(f"[yellow]Warning: Failed to process {wav_file.name}: {e}[/yellow]")
                error_count += 1

            progress.advance(task)

    # Save metadata for train/generate to read
    metadata = {
        "max_duration": max_duration,
        "sample_rate": audio_utils.SAMPLE_RATE,
        "n_mels": audio_utils.N_MELS,
        "n_fft": audio_utils.N_FFT,
        "hop_length": audio_utils.HOP_LENGTH,
        "spectrogram_shape": list(audio_utils.get_spectrogram_shape(max_duration)),
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    console.print()
    console.print(f"[bold green]Preprocessing complete![/bold green]")
    console.print(f"[dim]Processed: {processed_count} spectrograms[/dim]")
    if error_count > 0:
        console.print(f"[yellow]Errors: {error_count} files[/yellow]")
    console.print(f"[dim]Output directory: {output_dir}[/dim]")


@app.command()
def train(
    data_dir: Path = typer.Option(
        ..., "--data-dir", "-d",
        help="Directory containing preprocessed .npy spectrograms",
        exists=True,
        file_okay=False,
        dir_okay=True,
    ),
    model_path: Path = typer.Option(
        ..., "--model-path", "-m",
        help="Path to save trained model weights (.pth)",
    ),
    epochs: int = typer.Option(
        100, "--epochs", "-e",
        help="Number of training epochs",
        min=1,
    ),
    batch_size: int = typer.Option(
        32, "--batch-size", "-b",
        help="Training batch size",
        min=1,
    ),
    lr: float = typer.Option(
        1e-3, "--lr", "-l",
        help="Learning rate",
    ),
    z_dim: int = typer.Option(
        64, "--z-dim", "-z",
        help="Latent space dimension",
        min=1,
    ),
    kl_weight: float = typer.Option(
        0.001, "--kl-weight",
        help="Weight for KL divergence in loss",
    ),
):
    """Train the VAE model on preprocessed spectrograms.

    Trains a Convolutional VAE to learn the latent space of audio samples.
    Model weights and normalization parameters are saved for generation.
    """
    console.print("[bold blue]Neural Audio Synthesizer - Training[/bold blue]")
    console.print()

    # Create dataloader
    try:
        dataloader, dataset = create_dataloader(
            data_dir,
            batch_size=batch_size,
            shuffle=True,
            normalize=True,
        )
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)

    # Get input shape from dataset
    input_shape = dataset.spec_shape
    console.print(f"[dim]Spectrogram shape: {input_shape}[/dim]")
    console.print(f"[dim]Latent dimension: {z_dim}[/dim]")
    console.print()

    # Create model
    model = VAE(input_shape=input_shape, z_dim=z_dim)

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    console.print(f"[dim]Model parameters: {num_params:,}[/dim]")
    console.print()

    # Create trainer and train
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = Trainer(
        model=model,
        dataloader=dataloader,
        dataset=dataset,
        lr=lr,
        kl_weight=kl_weight,
        device=device,
    )

    trainer.train(epochs=epochs, save_path=model_path)


@app.command()
def generate(
    model_path: Path = typer.Option(
        ..., "--model-path", "-m",
        help="Path to trained model weights (.pth)",
        exists=True,
        file_okay=True,
        dir_okay=False,
    ),
    output_dir: Path = typer.Option(
        ..., "--output-dir", "-o",
        help="Directory to save generated audio files",
    ),
    count: int = typer.Option(
        10, "--count", "-c",
        help="Number of samples to generate",
        min=1,
    ),
    seed: Optional[int] = typer.Option(
        None, "--seed", "-s",
        help="Random seed for reproducibility",
    ),
):
    """Generate new audio samples from the trained model.

    Samples random points from the latent space and decodes them to audio.
    Uses Griffin-Lim algorithm to reconstruct waveforms from spectrograms.
    """
    console.print("[bold blue]Neural Audio Synthesizer - Generation[/bold blue]")
    console.print()

    # Set seed if provided
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        console.print(f"[dim]Random seed: {seed}[/dim]")

    # Load model
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, checkpoint = load_model(model_path, device)
        console.print(f"[dim]Loaded model from: {model_path}[/dim]")
        console.print(f"[dim]Device: {device}[/dim]")
    except Exception as e:
        console.print(f"[red]Error loading model: {e}[/red]")
        raise typer.Exit(1)

    # Get normalization params
    norm_params = checkpoint.get('normalization', {'global_min': -80.0, 'range': 80.0})
    global_min = norm_params['global_min']
    norm_range = norm_params['range']

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[dim]Generating {count} samples...[/dim]")
    console.print()

    with Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:

        task = progress.add_task("Generating...", total=count)

        for i in range(count):
            # Generate spectrogram
            with torch.no_grad():
                generated = model.generate(1, device)

            # Convert to numpy and denormalize
            spec = generated[0, 0].cpu().numpy()
            spec = spec * norm_range + global_min

            # Convert to audio
            audio = audio_utils.mel_spectrogram_to_audio(spec)

            # Save audio
            output_path = output_dir / f"generated_{i:04d}.wav"
            audio_utils.save_audio(audio, output_path)

            progress.advance(task)

    console.print()
    console.print(f"[bold green]Generation complete![/bold green]")
    console.print(f"[dim]Generated {count} samples in: {output_dir}[/dim]")


@app.command()
def info(
    model_path: Path = typer.Option(
        ..., "--model-path", "-m",
        help="Path to trained model weights (.pth)",
        exists=True,
        file_okay=True,
        dir_okay=False,
    ),
):
    """Display information about a trained model."""
    try:
        device = torch.device("cpu")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)

        console.print("[bold blue]Model Information[/bold blue]")
        console.print()
        console.print(f"Input shape: {checkpoint['input_shape']}")
        console.print(f"Latent dimension: {checkpoint['z_dim']}")
        console.print(f"Training epoch: {checkpoint['epoch'] + 1}")
        console.print(f"Final losses:")
        for key, value in checkpoint['losses'].items():
            console.print(f"  {key}: {value:.4f}")

        if 'normalization' in checkpoint:
            norm = checkpoint['normalization']
            console.print(f"Normalization:")
            console.print(f"  global_min: {norm['global_min']:.2f}")
            console.print(f"  range: {norm['range']:.2f}")

    except Exception as e:
        console.print(f"[red]Error loading model: {e}[/red]")
        raise typer.Exit(1)


def main():
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()
