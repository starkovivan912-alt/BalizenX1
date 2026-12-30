"""Generate text from a BPE-tokenized BalizenX1 checkpoint."""
from __future__ import annotations

import argparse
import torch

from balizen.model import BalizenX1
from balizen.safety import moderate_generation, moderate_text, refusal_for
from balizen.tokenizer import BPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with BalizenX1")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    prompt_check = moderate_text(args.prompt)
    if not prompt_check.allowed:
        print(refusal_for(prompt_check.category))
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if "tokenizer_state" not in checkpoint:
        raise SystemExit("Old checkpoint format. Retrain BalizenX1 with the BPE tokenizer.")
    tokenizer = BPETokenizer.from_state(checkpoint["tokenizer_state"])
    model = BalizenX1(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    if args.max_new_tokens < 1 or args.max_new_tokens >= model.block_size:
        parser.error("max-new-tokens must be positive and smaller than the context window")
    prompt_ids = tokenizer.encode(args.prompt or " ")
    prompt_ids = prompt_ids[-(model.block_size - args.max_new_tokens):]
    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(
        context, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, top_k=args.top_k,
        eos_token_id=tokenizer.eos_token_id,
    )
    generated = tokenizer.decode(output[0].tolist())
    print(moderate_generation(args.prompt, generated))


if __name__ == "__main__":
    main()
