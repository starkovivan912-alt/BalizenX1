"""Fine-tune a Qwen instruct model for Balizen AI using PEFT LoRA."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model


SYSTEM_PROMPT = (
    "You are Balizen AI, a helpful bilingual Russian and English assistant. "
    "You can help with general questions, programming, and technical tasks. "
    "Be accurate, explain uncertainty, and do not invent facts."
)


def read_jsonl(paths: str | list[str]) -> list[dict[str, str]]:
    if isinstance(paths, str):
        paths = [paths]
    rows: list[dict[str, str]] = []
    for name in paths:
        path = Path(name)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
                prompt = row.get("prompt", row.get("instruction"))
                response = row.get("response")
                context = row.get("context", "")
                if not isinstance(prompt, str) or not isinstance(response, str):
                    continue
                prompt = prompt.strip()
                response = response.strip()
                if isinstance(context, str) and context.strip() and "prompt" not in row:
                    prompt += "\n\nКонтекст:\n" + context.strip()
                if prompt and response:
                    rows.append({"prompt": prompt, "response": response})
    if not rows:
        raise ValueError("No valid prompt/response examples were found.")
    return rows


class ChatDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], tokenizer: Any, max_length: int):
        self.items: list[dict[str, list[int]]] = []
        for row in rows:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row["prompt"]},
            ]
            prompt_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
            full_ids = tokenizer.apply_chat_template(
                messages + [{"role": "assistant", "content": row["response"]}],
                tokenize=True,
                add_generation_prompt=False,
            )
            if hasattr(prompt_ids, "tolist"):
                prompt_ids = prompt_ids.tolist()
            if hasattr(full_ids, "tolist"):
                full_ids = full_ids.tolist()
            common = 0
            for left, right in zip(prompt_ids, full_ids):
                if left != right:
                    break
                common += 1
            if common == 0 or len(full_ids) <= common:
                continue
            answer_length = len(full_ids) - common
            if answer_length >= max_length:
                full_ids = full_ids[-max_length:]
                common = 0
            elif len(full_ids) > max_length:
                keep_prompt = max_length - answer_length
                prompt_part = full_ids[:common]
                if keep_prompt < len(prompt_part):
                    prompt_part = prompt_part[-keep_prompt:]
                full_ids = prompt_part + full_ids[common:]
                common = len(prompt_part)
            labels = [-100] * common + full_ids[common:]
            self.items.append({"input_ids": full_ids, "labels": labels})
        if not self.items:
            raise ValueError("No examples fit the configured context length.")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.items[index]


def make_collator(pad_token_id: int):
    def collate(rows: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        width = max(len(row["input_ids"]) for row in rows)
        input_ids, attention_mask, labels = [], [], []
        for row in rows:
            pad = width - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [pad_token_id] * pad)
            attention_mask.append([1] * len(row["input_ids"]) + [0] * pad)
            labels.append(row["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


@torch.no_grad()
def evaluate(model, loader, device: torch.device, use_fp16: bool) -> float:
    model.eval()
    losses = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
            output = model(**batch)
        if output.loss is not None and torch.isfinite(output.loss):
            losses.append(float(output.loss.item()))
    model.train()
    if not losses:
        raise RuntimeError("Validation did not produce a finite loss.")
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Balizen AI with Qwen + LoRA")
    parser.add_argument("--config", default="configs/qwen_lora.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    seed = int(config.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_name = config["model_name"]
    data_cfg = config["data"]
    train_cfg = config["training"]
    lora_cfg = config["lora"]
    max_length = int(train_cfg["max_seq_length"])
    train_rows = read_jsonl(data_cfg["train_path"])
    val_rows = read_jsonl(data_cfg["validation_path"])
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_data = ChatDataset(train_rows, tokenizer, max_length)
    val_data = ChatDataset(val_rows, tokenizer, max_length)
    collate = make_collator(tokenizer.pad_token_id)
    batch_size = int(train_cfg["batch_size"])
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, collate_fn=collate)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float16 if use_cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, low_cpu_mem_usage=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(lora_cfg["r"]),
            lora_alpha=int(lora_cfg["alpha"]),
            lora_dropout=float(lora_cfg["dropout"]),
            target_modules=list(lora_cfg["target_modules"]),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.to(device)
    model.print_trainable_parameters()

    epochs = int(train_cfg["epochs"])
    accumulation = int(train_cfg["gradient_accumulation_steps"])
    max_steps = int(train_cfg.get("max_steps", -1))
    steps_per_epoch = max(1, (len(train_loader) + accumulation - 1) // accumulation)
    total_steps = max_steps if max_steps > 0 else epochs * steps_per_epoch
    warmup_steps = int(total_steps * float(train_cfg["warmup_ratio"]))
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)
    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    global_step = 0
    logging_steps = max(1, int(train_cfg["logging_steps"]))
    eval_steps = max(1, int(train_cfg["eval_steps"]))
    save_steps = max(1, int(train_cfg["save_steps"]))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    print(f"Base model: {model_name}")
    print(f"Device: {device}; dtype: {dtype}")
    print(f"Training examples: {len(train_data):,}; validation examples: {len(val_data):,}")
    print(f"Context: {max_length}; effective batch size: {batch_size * accumulation}")

    running_loss = 0.0
    micro_steps = 0
    pending_micro_steps = 0
    stop = False
    for epoch in range(epochs):
        for batch_index, batch in enumerate(train_loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda):
                loss = model(**batch).loss
                scaled_loss = loss / accumulation
            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.detach().item())
            micro_steps += 1
            pending_micro_steps += 1
            last_batch = batch_index + 1 == len(train_loader)
            if pending_micro_steps >= accumulation or last_batch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    float(train_cfg["max_grad_norm"]),
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                pending_micro_steps = 0
                global_step += 1
                if global_step % logging_steps == 0:
                    print(
                        f"epoch {epoch + 1}/{epochs} | step {global_step}/{total_steps} "
                        f"| train loss {running_loss / micro_steps:.4f}"
                    )
                if global_step % eval_steps == 0 or global_step == total_steps:
                    val_loss = evaluate(model, val_loader, device, use_cuda)
                    print(f"validation loss: {val_loss:.4f}")
                    if val_loss < best_loss:
                        best_loss = val_loss
                        best_dir = output_dir / "best"
                        model.save_pretrained(best_dir)
                        tokenizer.save_pretrained(best_dir)
                        print(f"Saved best adapter: {best_dir}")
                if global_step % save_steps == 0:
                    checkpoint_dir = output_dir / f"step-{global_step}"
                    model.save_pretrained(checkpoint_dir)
                    tokenizer.save_pretrained(checkpoint_dir)
                if max_steps > 0 and global_step >= max_steps:
                    stop = True
                    break
        if stop:
            break

    final_dir = output_dir / "final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    (output_dir / "training_summary.json").write_text(
        json.dumps(
            {
                "base_model": model_name,
                "global_steps": global_step,
                "best_validation_loss": best_loss if best_loss < float("inf") else None,
                "train_examples": len(train_data),
                "validation_examples": len(val_data),
                "adapter": str(final_dir),
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"Training complete. Final adapter: {final_dir}")


if __name__ == "__main__":
    main()
