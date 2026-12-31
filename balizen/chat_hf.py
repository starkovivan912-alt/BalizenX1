"""Run Balizen AI using a Qwen base model and a trained PEFT adapter."""
from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from balizen.safety import moderate_text, refusal_for
from balizen.train_lora import SYSTEM_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with Balizen AI (Qwen + LoRA)")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default="checkpoints/balizen-qwen-lora/best")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested, but CUDA is unavailable.")
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else torch.device(args.device)
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, use_fast=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    history: list[dict[str, str]] = []
    print("Balizen AI — Qwen2.5 + LoRA")
    print(f"Device: {device}")
    print("Commands: /reset — clear history; /exit — quit.")

    while True:
        try:
            user_text = input("\nВы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nЧат завершён.")
            break
        if not user_text:
            continue
        command = user_text.lower()
        if command in {"/exit", "/quit", "выход"}:
            break
        if command == "/reset":
            history.clear()
            print("История очищена.")
            continue
        check = moderate_text(user_text)
        if not check.allowed:
            print(f"Balizen: {refusal_for(check.category)}")
            continue
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history[-10:])
        messages.append({"role": "user", "content": user_text})
        input_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(device)
        attention_mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=max(args.temperature, 1e-5),
                top_p=args.top_p,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(
            output[0, input_ids.shape[1]:], skip_special_tokens=True
        ).strip()
        output_check = moderate_text(answer)
        if not output_check.allowed:
            answer = refusal_for(output_check.category)
        if not answer:
            answer = "Модель не сформировала ответ. Попробуйте переформулировать запрос."
        print(f"Balizen: {answer}")
        history.extend([
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer},
        ])


if __name__ == "__main__":
    main()
