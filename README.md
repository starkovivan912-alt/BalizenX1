# BalizenX1

BalizenX1 is an experimental language model built from scratch with PyTorch.

The repository starts with a small decoder-only Transformer. It does not load pretrained model weights, tokenizers, or model checkpoints. The tokenizer in this first baseline maps UTF-8 bytes directly to token IDs (0–255), so there is no external tokenizer vocabulary.

## Status

**Stage 1: X1 Core baseline**

- Decoder-only Transformer with causal self-attention
- Byte-level UTF-8 tokenizer
- Training from plain-text files created and curated by the project
- Checkpoint save/load and text generation
- Small default configuration intended for experiments on GPUs with limited VRAM

This is a research baseline, not a capable general-purpose assistant yet. Useful language ability requires substantial, carefully curated training data and compute.

## Requirements

- Python 3.10+
- PyTorch 2.2+
- Optional CUDA-compatible PyTorch build for NVIDIA GPU training

Install dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Prepare your own training data

Create UTF-8 plain-text files:

- `data/train.txt`
- `data/val.txt`

Keep the data legally usable, accurately sourced, and free of private or sensitive information. Do not include material unless you have permission or a suitable license. Validation text should be separate from training text.

## Train

```bash
python -m balizen.train --config configs/base.json
```

The trainer writes checkpoints to `checkpoints/`.

## Generate

After training:

```bash
python -m balizen.generate --checkpoint checkpoints/latest.pt --prompt "Hello"
```

## Project layout

```text
balizen/       Model, byte tokenizer, training and generation code
configs/       Model and training configuration
data/          Your local training text (not committed)
checkpoints/   Local model checkpoints (not committed)
tests/         Automated tests
```

## License and usage

The source code license and the model-weights/data terms must be decided separately before public distribution. Training data may have terms that differ from this code repository. No third-party model weights are used by this project.
