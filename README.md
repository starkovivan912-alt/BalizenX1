# BalizenX1

BalizenX1 is an experimental Russian/English language-model research project built from scratch with PyTorch. It uses a small decoder-only Transformer and does not load pretrained model weights.

## Current architecture

- Byte-level BPE tokenizer trained only on the training corpus; UTF-8 bytes remain available as fallback tokens.
- Configured vocabulary target: 1,024 tokens (the final vocabulary can be smaller if the corpus does not contain enough repeated pairs).
- Transformer context window: 1,024 BPE tokens.
- Instruction-style dialogue training with response-only loss masking: prompt tokens are context, while loss is applied to assistant response tokens.
- Training alternates ordinary language-model batches and dialogue batches.
- Checkpoints include the exact tokenizer merge table so inference uses the same vocabulary.
- Best validation checkpoint is saved as `checkpoints/best.pt`; latest checkpoint is saved as `checkpoints/latest.pt`.

This remains a small experimental model, not a capable general-purpose assistant. A 1,024-token context window is not the same as long-term memory. The model can still produce incoherent or incorrect responses.

## Training corpus

The training configuration uses the original educational text, practice solutions, extended subject notes, and `data/dialogues_ru_en.jsonl`.

The dialogue file currently contains 133 hand-authored Russian and English instruction/answer examples across programming, mathematics, science, software engineering, and general assistant behavior. This is a starter set, not a large-scale dialogue corpus. Repetition or template-generated examples should not be mistaken for genuine diversity.

Validation files remain separate:
- `data/val.txt`
- `data/validation_subjects_ru_en.txt`
- `data/validation_dialogues_ru_en.jsonl`

Do not put validation data into the training list. The dialogue validation file contains 20 held-out examples. During training, the trainer reports its response-only dialogue loss and uses that metric to select `best.pt`; ordinary text validation loss is reported separately. Both validation sets are still small and should be expanded with independently authored examples before drawing strong conclusions about generalization.

## Install

- Python 3.10+
- PyTorch 2.2+
- Optional CUDA-compatible PyTorch build

```bash
pip install -r requirements.txt
```

## Train from scratch

```bash
python -m balizen.train --config configs/base.json
```

The tokenizer is learned from the training corpus at the beginning of each run. Training from scratch is required because the old byte-tokenizer checkpoints are incompatible with the new BPE vocabulary and 1,024-token context.

The default configuration uses batch size 4, 3,000 steps, and a 1,024-token context. Memory use depends on the GPU and PyTorch build. If CUDA runs out of memory, reduce `training.batch_size` to 2 or 1; keep the context at 1,024 unless you intentionally want to change the architecture.

## Console chat

After training:

```bash
python -m balizen.chat --checkpoint checkpoints/best.pt
```

In Google Colab:

```python
%cd /content/BalizenX1
!git pull origin main
!python -m pip install -r requirements.txt
!python -m balizen.train --config configs/base.json
```

When training finishes, launch the chat in a new cell:

```python
!python -m balizen.chat --checkpoint checkpoints/best.pt
```

Chat commands:
- `/reset` — clear conversation history
- `/help` — show help
- `/exit` — quit

The console chat keeps recent dialogue in the model's context window. It does not provide persistent memory across separate sessions.

## Generate one completion

```bash
python -m balizen.generate --checkpoint checkpoints/best.pt --prompt "Explain a Python function."
```

## Safety and limitations

The phrase-based moderation in `balizen/safety.py` is a limited baseline. It can miss paraphrases and produce false positives; it is not production-grade protection. Do not expose this prototype as an unsupervised public assistant.

Instruction examples teach a response format but do not guarantee instruction following, factual accuracy, reasoning ability, or safe behavior. Evaluate the model with held-out questions, code tests, and human review. The corpus is original starter material; before adding external text, verify that its license permits the intended use and document its source.

## Project layout

```text
balizen/       Transformer, BPE tokenizer, training, generation, console chat
configs/       Model and training configuration
data/          Educational corpus, dialogue examples, held-out validation text
docs/          Behavior and safety specifications
checkpoints/   Local checkpoints (not committed)
tests/         Automated tests
```

## License

The source-code license, dataset terms, and model-weight terms must be decided separately before public distribution. No third-party model weights are used by this project.
