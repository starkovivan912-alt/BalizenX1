# BalizenX1

BalizenX1 is an experimental bilingual language model built from scratch with PyTorch.

The repository starts with a small decoder-only Transformer. It does not load pretrained model weights, tokenizers, or model checkpoints. The tokenizer maps UTF-8 bytes directly to token IDs (0–255), so there is no external tokenizer vocabulary.

## Status

**Stage 1: X1 Core baseline**

- Decoder-only Transformer with causal self-attention
- Byte-level UTF-8 tokenizer
- Original Russian and English starter corpus
- Separate bilingual validation text
- Conversation behavior and safety policy specifications
- Checkpoint save/load and text generation

This is a research baseline, not a capable general-purpose assistant yet. The included corpus is small and intended for pipeline tests and initial experiments. It is not sufficient to produce broad language competence or reliable instruction following.

## Educational corpus

The training configuration combines data/train.txt and data/subjects_ru_en.txt. The expanded original bilingual starter material introduces:

- Russian and English grammar and language structure
- Python, Rust, C++, and C# programming fundamentals
- World history and historical source criticism
- Cell biology, genetics, evolution, ecology, and physiology
- Arithmetic, algebra, functions, probability, and mathematical reasoning
- Plane and solid geometry
- Mechanics, energy, thermodynamics, waves, optics, and electricity
- Scientific method and study skills

This is a compact introductory corpus, not a complete course, textbook, encyclopedia, or authoritative reference. It does not cover every topic, exception, historical debate, theorem, API, or scientific result. Verify important facts against current textbooks and authoritative sources. The material was written for this repository and does not intentionally reproduce third-party textbook passages. Check licenses and record sources before adding external material. Keep validation data separate from training data.

## Behavior and safety

- [Conversation behavior rules](docs/BEHAVIOR.md)
- [Safety policy](docs/SAFETY.md)

These documents describe intended behavior. **They are not an enforced safety filter.** The current training code performs next-byte language modeling; it does not implement instruction fine-tuning, moderation, or policy enforcement. A production assistant needs a separately implemented and tested input/output safety layer, plus a much larger, lawfully sourced dataset.

## Baseline moderation

Generation now checks prompts and generated text with bilingual phrase rules in `balizen/safety.py`. Tests are in `tests/test_safety.py`, and GitHub Actions runs the test suite on pushes and pull requests.

This gate is intentionally limited: phrase matching can miss reworded requests and can incorrectly flag benign text. It is not a semantic classifier and must not be relied on as the only safety control. Do not expose this prototype as an unsupervised public assistant. Improve it with a separately evaluated moderation component and adversarial tests before broader use.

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

## Training data

The repository includes:
- `data/train.txt`: original bilingual starter text
- `data/val.txt`: separate validation text

For meaningful language ability, expand the corpus with diverse, high-quality Russian and English material that you have the right to use. Keep sources documented, remove duplicates, exclude private or sensitive information, and keep validation data separate from training data. Do not add copyrighted material unless you have permission or a suitable license.

## Train

```bash
python -m balizen.train --config configs/base.json
```

The trainer writes checkpoints to `checkpoints/`.

## Console chat

After training, start an interactive terminal conversation:

```bash
python -m balizen.chat --checkpoint checkpoints/latest.pt
```

In Google Colab, run the same command in a code cell. Use `/reset` to clear the
conversation and `/exit` to stop it. Optional settings:

```bash
python -m balizen.chat --checkpoint checkpoints/latest.pt --max-new-tokens 160 --temperature 0.8 --top-k 40
```

The current model is a small next-byte language model, not an instruction-tuned
chat assistant. Its short context window (128 bytes) and limited training corpus
mean replies may be incoherent, repetitive, or incorrect. The chat interface
does not change the model's underlying capabilities; baseline phrase moderation
is not production-grade safety protection.

## Generate

After training:

```bash
python -m balizen.generate --checkpoint checkpoints/latest.pt --prompt "Hello"
```

## Project layout

```text
balizen/       Model, byte tokenizer, training and generation code
configs/       Model and training configuration
data/          Bilingual starter corpus and validation text
docs/          Behavior and safety specifications
checkpoints/   Local model checkpoints (not committed)
tests/         Automated tests
```

## License and usage

The source code license and the model-weights/data terms must be decided separately before public distribution. Training data may have terms that differ from this code repository. No third-party model weights are used by this project.


## Practice examples and validation split

Training also includes:
- `data/practice_solutions_ru_en.txt`: worked problems and code examples for Python, Rust, C++, C#, mathematics, geometry, physics, biology, history, and scientific reasoning.
- `data/extended_subjects_ru_en.txt`: additional bilingual notes covering grammar, data structures, language concepts, history methods, biology, mathematics, geometry, and physics.

The held-out evaluation material is stored separately in `data/validation_subjects_ru_en.txt`. The base configuration includes it in `val_path`, not `train_path`. Keep validation files out of every training list; using them for gradient updates would contaminate the evaluation. The validation set is still a small hand-written starter set, not a statistically representative benchmark. Add many independently reviewed examples before drawing strong conclusions about generalization.

The practice file contains worked solutions to illustrate reasoning, not just final answers. Code examples are educational and should be run and tested in the relevant language version before use in production.
