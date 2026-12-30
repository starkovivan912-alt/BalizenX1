"""Interactive console chat for a locally trained BalizenX1 checkpoint.

BalizenX1 is a byte-level language model, not an instruction-tuned assistant.
The chat template provides conversational context but cannot create capabilities
that were not learned during training.
"""
from __future__ import annotations

import argparse

import torch

from balizen.model import BalizenX1
from balizen.safety import moderate_text, refusal_for
from balizen.tokenizer import ByteTokenizer


def load_model(checkpoint_path: str, requested_device: str) -> tuple[BalizenX1, torch.device]:
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = BalizenX1(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, device


@torch.inference_mode()
def reply(
    model: BalizenX1,
    tokenizer: ByteTokenizer,
    history: str,
    user_text: str,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> str:
    prompt = f"{history}Пользователь: {user_text}\nBalizen:"
    input_ids = tokenizer.encode(prompt)
    # The model has a short context window; keep only the newest bytes.
    input_ids = input_ids[-model.block_size:]
    context = torch.tensor([input_ids], dtype=torch.long, device=device)
    output = model.generate(
        context,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k if top_k > 0 else None,
    )
    generated_ids = output[0, context.shape[1]:].tolist()
    return tokenizer.decode(generated_ids).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a trained BalizenX1 checkpoint")
    parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than 0")
    if args.top_k < 0:
        parser.error("--top-k cannot be negative")

    try:
        model, device = load_model(args.checkpoint, args.device)
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Не удалось загрузить модель: {exc}") from exc

    tokenizer = ByteTokenizer()
    history = ""
    print("BalizenX1 — консольный чат")
    print(f"Устройство: {device}")
    print("Команды: /reset — очистить историю, /help — справка, /exit — выйти.")
    print("Примечание: это экспериментальная языковая модель, а не готовый ИИ-помощник.")

    while True:
        try:
            user_text = input("\nВы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nЗавершение чата.")
            break

        if not user_text:
            continue
        command = user_text.lower()
        if command in {"/exit", "exit", "выход", "/quit"}:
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
            answer = "Модель не сгенерировала ответ. Попробуйте переформулировать запрос."

        print(f"Balizen: {answer}")
        history += f"Пользователь: {user_text}\nBalizen: {answer}\n"


if __name__ == "__main__":
    main()
