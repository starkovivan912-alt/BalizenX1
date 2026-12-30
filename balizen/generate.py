"""Generate text from a trained BalizenX1 checkpoint with baseline safety checks."""

from __future__ import annotations

import argparse

import torch

from balizen.model import BalizenX1
from balizen.safety import moderate_generation, moderate_text, refusal_for
from balizen.tokenizer import ByteTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with BalizenX1")
    parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    prompt_check = moderate_text(args.prompt)
    if not prompt_check.allowed:
        print(refusal_for(prompt_check.category))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = BalizenX1(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    tokenizer = ByteTokenizer()
    prompt_ids = tokenizer.encode(args.prompt) or [32]
    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(
        context,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    generated = tokenizer.decode(output[0].tolist())
    print(moderate_generation(args.prompt, generated))


if __name__ == "__main__":
    main()
