"""Train BalizenX1 from locally supplied plain-text data."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from balizen.model import BalizenX1
from balizen.tokenizer import ByteTokenizer


def load_tokens(paths: str | list[str], tokenizer: ByteTokenizer) -> torch.Tensor:
    """Load one UTF-8 text file or concatenate a configured list of files."""
    if isinstance(paths, str):
        paths = [paths]
    if not paths:
        raise ValueError("At least one data file must be configured.")

    parts: list[str] = []
    for path in paths:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Data file not found: {file_path}. Add permitted UTF-8 text data."
            )
        content = file_path.read_text(encoding="utf-8")
        if not content.strip():
            raise ValueError(f"Data file is empty: {file_path}")
        parts.append(content)

    return torch.tensor(tokenizer.encode("\n\n".join(parts)), dtype=torch.long)


def get_batch(
    tokens: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tokens.numel() <= block_size:
        raise ValueError(
            f"Dataset needs more than {block_size} bytes; found {tokens.numel()}."
        )
    starts = torch.randint(0, tokens.numel() - block_size - 1, (batch_size,))
    x = torch.stack([tokens[i:i + block_size] for i in starts])
    y = torch.stack([tokens[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: BalizenX1,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
    eval_batches: int,
) -> dict[str, float]:
    model.eval()
    results: dict[str, float] = {}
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
    seed = int(config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_cfg = config["model"]
    train_cfg = config["training"]
    tokenizer = ByteTokenizer()
    device_name = config.get("device", "auto")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto"
        else device_name
    )

    train_tokens = load_tokens(config["data"]["train_path"], tokenizer)
    val_tokens = load_tokens(config["data"]["val_path"], tokenizer)
    block_size = int(model_cfg["block_size"])
    batch_size = int(train_cfg["batch_size"])
    for label, tokens in (("train", train_tokens), ("validation", val_tokens)):
        if tokens.numel() <= block_size + 1:
            raise ValueError(f"{label} data must contain more than {block_size + 1} bytes")

    model = BalizenX1(**model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    checkpoint_dir = Path(train_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    max_steps = int(train_cfg["max_steps"])
    eval_interval = int(train_cfg["eval_interval"])

    print(f"Device: {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Train bytes: {train_tokens.numel():,}; validation bytes: {val_tokens.numel():,}")

    for step in range(1, max_steps + 1):
        model.train()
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
            print(
                f"step {step}/{max_steps} | "
                f"train loss {metrics['train']:.4f} | "
                f"val loss {metrics['val']:.4f} | "
                f"val perplexity {math.exp(min(metrics['val'], 20)):.2f}"
            )
            torch.save(
                {
                    "model_config": model_cfg,
                    "model_state": model.state_dict(),
                    "step": step,
                    "validation_loss": metrics["val"],
                },
                checkpoint_dir / "latest.pt",
            )


if __name__ == "__main__":
    main()
