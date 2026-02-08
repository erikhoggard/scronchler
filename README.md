# Neural Sampler

Neural Audio Synthesizer - Generate new audio samples using a Variational Autoencoder (VAE). Train on existing audio samples to learn their latent space representation, then generate novel variations.

## Installation

Using Nix:
```bash
nix develop    # Enter dev environment with all dependencies
```

Or with pip:
```bash
pip install -e .
```

## Quick Start

```bash
# 1. Preprocess audio files into spectrograms
neural-sampler preprocess -i ./samples -o ./data -a

# 2. Train the VAE model
neural-sampler train -d ./data -m ./model.pth -e 100

# 3. Generate new audio samples
neural-sampler generate -m ./model.pth -o ./output -c 10
```

## Commands

### preprocess

Convert .wav files to mel-spectrograms for training.

```bash
neural-sampler preprocess --input-dir ./samples --output-dir ./data
```

| Option | Description |
|--------|-------------|
| `-i, --input-dir` | Directory containing .wav files (required) |
| `-o, --output-dir` | Directory to save spectrograms (required) |
| `-a, --augment` | Generate 5x augmented variations (pitch shift, time stretch, noise) |

### train

Train the VAE model on preprocessed spectrograms.

```bash
neural-sampler train --data-dir ./data --model-path ./model.pth --epochs 100
```

| Option | Description |
|--------|-------------|
| `-d, --data-dir` | Directory with .npy spectrograms (required) |
| `-m, --model-path` | Path to save model weights (required) |
| `-e, --epochs` | Number of training epochs (default: 100) |
| `-b, --batch-size` | Batch size (default: 32) |
| `-l, --lr` | Learning rate (default: 0.001) |
| `-z, --z-dim` | Latent space dimension (default: 64) |
| `--kl-weight` | KL divergence weight (default: 0.001) |

### generate

Generate new audio samples from the trained model.

```bash
neural-sampler generate --model-path ./model.pth --output-dir ./output --count 10
```

| Option | Description |
|--------|-------------|
| `-m, --model-path` | Path to trained model (required) |
| `-o, --output-dir` | Directory to save generated .wav files (required) |
| `-c, --count` | Number of samples to generate (default: 10) |
| `-s, --seed` | Random seed for reproducibility |
| `-v, --vocoder` | Path to trained HiFi-GAN vocoder (optional, uses Griffin-Lim if not provided) |

### train-vocoder

Train a HiFi-GAN neural vocoder for higher quality audio generation.

```bash
neural-sampler train-vocoder -a ./samples -s ./data -o ./vocoder.pth -e 100
```

| Option | Description |
|--------|-------------|
| `-a, --audio-dir` | Directory containing original .wav files (required) |
| `-s, --spec-dir` | Directory containing preprocessed spectrograms (required) |
| `-o, --output` | Path to save vocoder weights (required) |
| `-e, --epochs` | Number of training epochs (default: 100) |
| `-b, --batch-size` | Batch size (default: 8) |
| `-l, --lr` | Learning rate (default: 0.0002) |

**Note:** Vocoder training requires matching audio/spectrogram pairs (same filenames). Train on the same samples you preprocessed.

### info

Display information about a trained model.

```bash
neural-sampler info --model-path ./model.pth
```

## Workflow

### 1. Collect Audio Samples

Gather .wav files of the sounds you want the model to learn. For best results:
- Use similar types of sounds (e.g., all drum hits, all synth pads)
- Keep them around 2 seconds or shorter (longer gets trimmed)

#### How many samples do I need?

With the `-a` augment flag, each sample produces 5 spectrograms (original + 4 augmented). Augmentation adds *variations* but not truly *new* information.

| Original Samples | With Augmentation | Expected Result |
|------------------|-------------------|-----------------|
| 50-100 | 250-500 | Works, but outputs will sound similar to each other |
| 100-300 | 500-1500 | Decent variety, especially for percussive sounds |
| 300+ | 1500+ | Good results |

For small datasets, also try:
- Lower `-z` (e.g., 32) to force simpler representations
- Higher `--kl-weight` (e.g., 0.01) to encourage more variation

### 2. Preprocess

```bash
neural-sampler preprocess -i ./samples -o ./data -a
```

Converts audio to spectrograms. The `-a` flag creates augmented versions (5x more training data), which helps with smaller datasets.

### 3. Train

```bash
neural-sampler train -d ./data -m ./model.pth -e 100
```

Watch the loss values. Training is done when loss plateaus or you hit your epoch limit.

You may need to experiment with:
- `-z` (latent dim) — lower = more abstract, higher = more detailed
- `--kl-weight` — higher = more variation, lower = closer reconstructions

### 4. Evaluate & Iterate

```bash
neural-sampler generate -m ./model.pth -o ./output -c 10
```

Listen to the outputs. Common issues:
- **Muddy/generic** → need more training data or epochs
- **Too similar** → increase kl-weight or z-dim
- **Artifacts** → Griffin-Lim limitation (see below)

## Expectations

This is a VAE with Griffin-Lim reconstruction (256 iterations). Output quality will be:
- **Good** for percussive/textural sounds (drums, noise, FX)
- **Decent** for short tonal sounds (stabs, plucks)
- **Mediocre** for melodic/sustained sounds (Griffin-Lim struggles here)

### Optional: HiFi-GAN Vocoder

For potentially higher quality, you can train a HiFi-GAN vocoder:

```bash
# After preprocessing, train vocoder on your samples
neural-sampler train-vocoder -a ./samples -s ./data -o ./vocoder.pth -e 100

# Use vocoder during generation
neural-sampler generate -m ./model.pth -o ./output -c 10 -v ./vocoder.pth
```

**When to use the vocoder:**

| Dataset Size | Recommendation |
|--------------|----------------|
| < 100 samples | Skip vocoder, use Griffin-Lim (256 iterations) |
| 100-300 samples | Vocoder might help, worth trying |
| 300+ samples | Vocoder likely to outperform Griffin-Lim |

HiFi-GAN's architecture is general-purpose (not speech-specific), but it needs sufficient data to learn. With small datasets, the improved Griffin-Lim may produce comparable results.

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 8 GB | 16 GB |
| GPU | None (CPU works) | CUDA GPU, 4+ GB VRAM |
| Storage | 2 GB | SSD for faster I/O |

GPU is strongly recommended for training. CPU training works but is slow.

## Building

```bash
nix build
./result/bin/neural-sampler --help
```

## RAVE (High-Quality Melodic Synthesis)

For melodic content like piano, use RAVE instead of VAE:

```bash
# 1. Preprocess for RAVE
scronchler rave-preprocess -i ./samples -o ./rave-data

# 2. Train RAVE (takes several hours)
scronchler rave-train -d ./rave-data -o ./rave-model --config v2

# 3. Export model
scronchler rave-export -r ./rave-model

# 4. Generate
scronchler rave-generate -m ./rave-model/model.ts -i ./samples -o ./output -c 10
```

| Feature | VAE | RAVE |
|---------|-----|------|
| Training time | ~30 min | Several hours |
| Best for | Drums, percussion, textures | Piano, melodic, harmonic |
| Quality | Good | Excellent |
| Realtime | No | Yes (20x faster) |

RAVE configs:
- `v2`: Default, good balance (recommended)
- `v2_small`: Faster training, smaller model
- `discrete`: Discrete latent codes

## Technical Details

- Automatically uses CUDA if available, falls back to CPU
- Audio is standardized to 48 kHz sample rate and 2-second duration
- Spectrograms use 128 mel-bands
- Griffin-Lim algorithm (256 iterations) converts VAE spectrograms to audio
- RAVE uses neural vocoder for direct audio synthesis
