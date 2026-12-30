import torch

from balizen.model import BalizenX1
from balizen.tokenizer import BPETokenizer
from balizen.train import get_dialogue_batch


def test_bpe_tokenizer_round_trip() -> None:
    sample = "BalizenX1 — привет! Hello, world."
    tokenizer = BPETokenizer.train([sample, sample, "Привет, мир!"], vocab_size=300)
    encoded = tokenizer.encode(sample)
    assert tokenizer.decode(encoded) == sample
    assert tokenizer.decode(encoded + [tokenizer.eos_token_id]) == sample
    restored = BPETokenizer.from_state(tokenizer.to_state())
    assert restored.decode(restored.encode(sample)) == sample


def test_model_forward_and_loss() -> None:
    model = BalizenX1(
        vocab_size=300,
        block_size=32,
        n_embd=32,
        n_layer=2,
        n_head=4,
        dropout=0.0,
    )
    tokens = torch.randint(0, 300, (2, 32))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 32, 300)
    assert loss is not None
    assert torch.isfinite(loss)


def test_model_generation_length() -> None:
    model = BalizenX1(
        vocab_size=300,
        block_size=32,
        n_embd=32,
        n_layer=1,
        n_head=4,
        dropout=0.0,
    )
    result = model.generate(torch.tensor([[65, 66]]), max_new_tokens=3)
    assert result.shape == (1, 5)


def test_dialogue_batch_masks_user_prompt_loss() -> None:
    tokenizer = BPETokenizer.train(
        ["### Пользователь:\nПривет\n### Balizen:\nЗдравствуйте"],
        vocab_size=320,
    )
    x, y = get_dialogue_batch(
        [{"prompt": "Привет", "response": "Здравствуйте"}],
        tokenizer, batch_size=1, block_size=64, device=torch.device("cpu"),
    )
    assert x.shape == (1, 64)
    assert y.shape == (1, 64)
    assert (y == -100).any()
    assert (y != -100).any()
