# BalizenX1 / Balizen AI

BalizenX1 is an experimental language-model project. The current recommended path is to adapt a pretrained Qwen model with PEFT LoRA instead of training a small Transformer from random initialization.

## Recommended architecture

- Base model: `Qwen/Qwen2.5-0.5B-Instruct`
- Fine-tuning: Hugging Face Transformers + PEFT LoRA
- Dataset pipeline: JSONL prompt/response examples
- Training environment: Google Colab GPU
- Adapter output: `checkpoints/balizen-qwen-lora/`

The base model already has general language capabilities. LoRA learns a smaller set of additional parameters for Balizen's response style and task distribution. It does not train a new foundation model from scratch and does not guarantee that the model learns every example or becomes factually reliable.

## Install

Python 3.10+ is recommended.

```bash
python -m pip install -r requirements.txt
```

## Google Colab

Select a GPU runtime, then run:

```python
!git clone https://github.com/starkovivan912-alt/BalizenX1.git
%cd BalizenX1
!python -m pip install -r requirements.txt
!python -m balizen.prepare_dolly
!python -m balizen.train_lora --config configs/qwen_lora.json
```

The Dolly source file must exist at `data/raw/databricks-dolly-15k.jsonl`. It is tracked in this repository. The preparation script creates the train and validation JSONL files under `data/processed/dolly/`.

The configuration also includes `data/dialogues_ru_en.jsonl` as additional training data. Validation is taken from the held-out Dolly split. Do not add validation examples to the training paths.

## Run Balizen AI

After training:

```bash
!python -m balizen.chat_hf
```

To select another adapter directory:

```bash
!python -m balizen.chat_hf --adapter checkpoints/balizen-qwen-lora/final
```

The default chat command loads the Qwen base model and the best validation adapter. The adapter directory is not a standalone full model; keep the base model identifier available.

## Training configuration

Edit `configs/qwen_lora.json` to change sequence length, epochs, batch size, learning rate, and LoRA rank. The initial settings are conservative for a Colab GPU. If CUDA runs out of memory, lower `batch_size` to 1 and/or `max_seq_length` to 768. Gradient accumulation controls the effective batch size without requiring all examples to fit in GPU memory simultaneously.

The trainer saves:
- `best/` — adapter with the lowest measured validation loss;
- `final/` — adapter from the final training step;
- `step-N/` — periodic adapter snapshots;
- `training_summary.json` — run metadata.

Validation loss is a useful training signal, not proof of answer quality. Evaluate the resulting model on separate questions and programming tasks that were not included in training.

## Legacy from-scratch experiment

The earlier custom Transformer remains in `balizen/model.py`, `balizen/tokenizer.py`, `balizen/train.py`, and `balizen/chat.py`. It is retained for reproducibility, but it is no longer the recommended Balizen AI training path. Its checkpoints are incompatible with Qwen LoRA adapters.

## Dataset and licensing

The Dolly dataset has its own upstream terms. Review the source dataset license and attribution requirements before redistributing the dataset or a derivative. The code license does not automatically grant rights to third-party data or model weights. Qwen model terms must also be followed when distributing derivatives.

## Limitations

This is an experimental fine-tuning project. Small datasets can cause overfitting, and LoRA cannot compensate for poor or narrow training data. Do not expose the prototype as an unsupervised public assistant without appropriate evaluation, monitoring, and safety work.
