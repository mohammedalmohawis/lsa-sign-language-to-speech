import torch

from src.models.temporal_model import build_model


def _batch(batch_size=4, seq_len=20, input_dim=258):
    x = torch.randn(batch_size, seq_len, input_dim)
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    mask[0, 15:] = False  # exercise padding/masking on at least one sample
    return x, mask


def test_gru_forward_shape_and_finite():
    model = build_model("gru", input_dim=258, n_classes=64, hidden_dim=16, num_layers=1)
    x, mask = _batch()
    logits = model(x, mask)
    assert logits.shape == (4, 64)
    assert torch.isfinite(logits).all()


def test_transformer_forward_shape_and_finite():
    model = build_model("transformer", input_dim=258, n_classes=64, d_model=16, nhead=2, num_layers=1)
    x, mask = _batch()
    logits = model(x, mask)
    assert logits.shape == (4, 64)
    assert torch.isfinite(logits).all()


def test_build_model_rejects_unknown_arch():
    try:
        build_model("lstm-of-doom", input_dim=258, n_classes=64)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_gru_backward_pass_produces_gradients():
    model = build_model("gru", input_dim=258, n_classes=64, hidden_dim=16, num_layers=1)
    x, mask = _batch()
    logits = model(x, mask)
    loss = logits.sum()
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert any(g > 0 for g in grad_norms)
