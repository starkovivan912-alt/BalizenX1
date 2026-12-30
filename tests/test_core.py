import torch

from balizen.model import BalizenX1
from balizen.tokenizer import ByteTokenizer


def test_byte_tokenizer_round_trip() -> None:
    tokenizer = ByteTokenizer()
    sample = "BalizenX1 — привет"
    assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_model_forward_and_loss() -> None:
    model = BalizenX1(
        vocab_size=256,
        block_size=16,
        n_embd=32,
        n_layer=2,
        n_head=4,
        dropout=0.0,
    )
    tokens = torch.randint(0, 256, (2, 16))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 16, 256)
    assert loss is not None
    assert torch.isfinite(loss)


def test_model_generation_length() -> None:
    model = BalizenX1(
        vocab_size=256,
        block_size=16,
        n_embd=32,
        n_layer=1,
        n_head=4,
        dropout=0.0,
    )
    result = model.generate(torch.tensor([[65, 66]]), max_new_tokens=3)
    assert result.shape == (1, 5)
