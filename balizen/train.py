"""Train BalizenX1 with language-modeling and response-only dialogue batches."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from balizen.model import BalizenX1
from balizen.tokenizer import BPETokenizer


def load_texts(paths: str | list[str]) -> list[str]:
    if isinstance(paths, str):
        paths = [paths]
    if not paths:
        raise ValueError("At least one data file must be configured.")
    texts = []
    for path in paths:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Data file not found: {file_path}")
        content = file_path.read_text(encoding="utf-8")
        if not content.strip():
            raise ValueError(f"Data file is empty: {file_path}")
        texts.append(content)
    return texts


def load_dialogues(path: str) -> list[dict[str, str]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dialogue file not found: {file_path}")
    rows = []
    for line_number, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("prompt"), str) or not isinstance(row.get("response"), str):
            raise ValueError(f"Invalid dialogue record at {file_path}:{line_number}")
        rows.append(row)
    if not rows:
        raise ValueError(f"No dialogue examples found in {file_path}")
    return rows


def render_dialogue(prompt: str, response: str) -> str:
    return f"### Пользователь:\n{prompt.strip()}\n### Balizen:\n{response.strip()}\n"


def get_batch(
    tokens: torch.Tensor, batch_size: int, block_size: int, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tokens.numel() <= block_size + 1:
        raise ValueError(f"Dataset needs more than {block_size + 1} tokens; found {tokens.numel()}.")
    starts = torch.randint(0, tokens.numel() - block_size - 1, (batch_size,))
    x = torch.stack([tokens[i:i + block_size] for i in starts])
    y = torch.stack([tokens[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def get_dialogue_batch(
    dialogues: list[dict[str, str]], tokenizer: BPETokenizer, batch_size: int,
    block_size: int, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = torch.zeros((batch_size, block_size), dtype=torch.long)
    targets = torch.full((batch_size, block_size), -100, dtype=torch.long)
    for row in range(batch_size):
        item = random.choice(dialogues)
        prompt_text = f"### Пользователь:\n{item['prompt'].strip()}\n### Balizen:\n"
        prompt_ids = tokenizer.encode(prompt_text)
        answer_ids = tokenizer.encode(item["response"].strip() + "\n") + [tokenizer.eos_token_id]
        answer_ids = answer_ids[:block_size]
        prompt_ids = prompt_ids[-max(1, block_size - len(answer_ids)):]
        combined = prompt_ids + answer_ids
        if len(combined) < 2:
            continue
        sequence = torch.tensor(combined[:block_size + 1], dtype=torch.long)
        x = sequence[:-1]
        y = sequence[1:].clone()
        prompt_target_count = max(0, len(prompt_ids) - 1)
        y[:prompt_target_count] = -100
        length = min(x.numel(), block_size)
        inputs[row, :length] = x[:length]
        targets[row, :length] = y[:length]
    if torch.all(targets == -100):
        raise ValueError("Dialogue batch contains no response targets.")
    return inputs.to(device), targets.to(device)


@torch.no_grad()
def estimate_dialogue_loss(
    model: BalizenX1, dialogues: list[dict[str, str]], tokenizer: BPETokenizer,
    batch_size: int, block_size: int, device: torch.device, eval_batches: int,
) -> float:
    model.eval()
    losses = []
    for _ in range(eval_batches):
        x, y = get_dialogue_batch(dialogues, tokenizer, batch_size, block_size, device)
        _, loss = model(x, y)
        assert loss is not None
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def estimate_loss(
    model: BalizenX1, train_tokens: torch.Tensor, val_tokens: torch.Tensor,
    batch_size: int, block_size: int, device: torch.device, eval_batches: int,
) -> dict[str, float]:
    model.eval()
    results = {}
    for name, tokens in (("train", train_tokens), ("val", val_tokens)):
        losses = []
        for _ in range(eval_batches):
            x, y = get_batch(tokens, batch_size, block_size, device)
            _, loss = model(x, y)
            assert loss is not None
            losses.append(loss.item())
        results[name] = sum(losses) / len(losses)
    model.train()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BalizenX1 from scratch")
    parser.add_argument("--config", default="configs/base.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    random.seed(int(config["seed"]))
    torch.manual_seed(int(config["seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(config["seed"]))

    train_texts = load_texts(config["data"]["train_path"])
    val_texts = load_texts(config["data"]["val_path"])
    dialogue_path = config["data"].get("dialogue_path")
    dialogues = load_dialogues(dialogue_path) if dialogue_path else []
    dialogue_val_path = config["data"].get("dialogue_val_path")
    dialogue_val = load_dialogues(dialogue_val_path) if dialogue_val_path else []
    tokenizer_texts = train_texts + [
        render_dialogue(row["prompt"], row["response"]) for row in dialogues
    ]
    tokenizer_cfg = config.get("tokenizer", {})
    tokenizer = BPETokenizer.train(
        tokenizer_texts,
        vocab_size=int(tokenizer_cfg.get("vocab_size", 1024)),
        min_frequency=int(tokenizer_cfg.get("min_frequency", 2)),
    )
    train_tokens = torch.tensor(
        [token for text in train_texts for token in tokenizer.encode(text + "\n")],
        dtype=torch.long,
    )
    val_tokens = torch.tensor(
        [token for text in val_texts for token in tokenizer.encode(text + "\n")],
        dtype=torch.long,
    )

    model_cfg = dict(config["model"])
    model_cfg["vocab_size"] = tokenizer.vocab_size
    train_cfg = config["training"]
    device_name = config.get("device", "auto")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto" else device_name
    )
    block_size = int(model_cfg["block_size"])
    batch_size = int(train_cfg["batch_size"])
    for label, tokens in (("training", train_tokens), ("validation", val_tokens)):
        if tokens.numel() <= block_size + 1:
            raise ValueError(f"{label} data must contain more than {block_size + 1} tokens")

    model = BalizenX1(**model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    checkpoint_dir = Path(train_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    max_steps = int(train_cfg["max_steps"])
    eval_interval = int(train_cfg["eval_interval"])
    best_val = float("inf")

    print(f"Device: {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Tokenizer: byte-level BPE, vocabulary {tokenizer.vocab_size}")
    print(f"Context: {block_size} tokens")
    print(f"Train tokens: {train_tokens.numel():,}; validation tokens: {val_tokens.numel():,}")
    print(f"Instruction examples: {len(dialogues)}; held-out dialogue examples: {len(dialogue_val)}")

    for step in range(1, max_steps + 1):
        model.train()
        if dialogues and step % 2 == 0:
            x, y = get_dialogue_batch(dialogues, tokenizer, batch_size, block_size, device)
        else:
            x, y = get_batch(train_tokens, batch_size, block_size, device)
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
        optimizer.step()

        if step == 1 or step % eval_interval == 0 or step == max_steps:
            metrics = estimate_loss(
                model, train_tokens, val_tokens, batch_size,
                block_size, device, int(train_cfg["eval_batches"]),
            )
            dialogue_val_loss = None
            if dialogue_val:
                dialogue_val_loss = estimate_dialogue_loss(
                    model, dialogue_val, tokenizer, batch_size,
                    block_size, device, int(train_cfg["eval_batches"]),
                )
            score = dialogue_val_loss if dialogue_val_loss is not None else metrics["val"]
            extra = f" | dialogue val loss {dialogue_val_loss:.4f}" if dialogue_val_loss is not None else ""
            print(
                f"step {step}/{max_steps} | train loss {metrics['train']:.4f} | "
                f"val loss {metrics['val']:.4f} | "
                f"val perplexity {math.exp(min(metrics['val'], 20)):.2f}{extra}"
            )
            checkpoint = {
                "model_config": model_cfg,
                "model_state": model.state_dict(),
                "tokenizer_state": tokenizer.to_state(),
                "step": step,
                "validation_loss": metrics["val"],
                "validation_dialogue_loss": dialogue_val_loss,
            }
            torch.save(checkpoint, checkpoint_dir / "latest.pt")
            if score < best_val:
                best_val = score
                torch.save(checkpoint, checkpoint_dir / "best.pt")


if __name__ == "__main__":
    main()
