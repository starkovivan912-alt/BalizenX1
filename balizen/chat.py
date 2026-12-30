"""Interactive console chat using the BPE tokenizer stored in a checkpoint."""
from __future__ import annotations

import argparse

import torch

from balizen.model import BalizenX1
from balizen.safety import moderate_text, refusal_for
from balizen.tokenizer import BPETokenizer


def load_model(checkpoint_path: str, requested_device: str):
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but CUDA is unavailable.")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if "tokenizer_state" not in checkpoint:
        raise RuntimeError(
            "Checkpoint uses the old byte tokenizer. Train the new BPE model first."
        )
    tokenizer = BPETokenizer.from_state(checkpoint["tokenizer_state"])
    model = BalizenX1(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, tokenizer, device


@torch.inference_mode()
def reply(model, tokenizer, history, user_text, device, max_new_tokens, temperature, top_k):
    prompt = f"{history}### Пользователь:\n{user_text.strip()}\n### Balizen:\n"
    prompt_ids = tokenizer.encode(prompt)
    context_limit = max(1, model.block_size - max_new_tokens)
    prompt_ids = prompt_ids[-context_limit:]
    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(
        context,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k if top_k > 0 else None,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output[0, context.shape[1]:].tolist()).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a trained BalizenX1 model")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.temperature <= 0 or args.top_k < 0:
        parser.error("temperature must be positive and top-k cannot be negative")

    try:
        model, tokenizer, device = load_model(args.checkpoint, args.device)
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Не удалось загрузить модель: {exc}") from exc
    if args.max_new_tokens >= model.block_size:
        parser.error("--max-new-tokens must be smaller than the model context window")

    history = ""
    print("BalizenX1 — консольный чат")
    print(f"Устройство: {device} | Контекст: {model.block_size} токенов")
    print(f"Токенизатор: BPE | Словарь: {tokenizer.vocab_size} токенов")
    print("Команды: /reset — очистить историю, /help — справка, /exit — выйти.")
    print("Модель экспериментальная; ответы могут содержать ошибки.")

    while True:
        try:
            user_text = input("\nВы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nЗавершение чата.")
            break
        if not user_text:
            continue
        command = user_text.lower()
        if command in {"/exit", "/quit", "exit", "выход"}:
            print("Чат завершён.")
            break
        if command == "/reset":
            history = ""
            print("История очищена.")
            continue
        if command == "/help":
            print("Введите сообщение. /reset очищает историю, /exit завершает чат.")
            continue

        check = moderate_text(user_text)
        if not check.allowed:
            print(f"Balizen: {refusal_for(check.category)}")
            continue
        try:
            answer = reply(
                model, tokenizer, history, user_text, device,
                args.max_new_tokens, args.temperature, args.top_k,
            )
        except (RuntimeError, ValueError) as exc:
            print(f"Ошибка генерации: {exc}")
            continue
        output_check = moderate_text(answer)
        if not output_check.allowed:
            answer = refusal_for(output_check.category)
        if not answer:
            answer = "Модель не сформировала ответ. Попробуйте переформулировать запрос."
        print(f"Balizen: {answer}")
        history += f"### Пользователь:\n{user_text}\n### Balizen:\n{answer}\n"


if __name__ == "__main__":
    main()
