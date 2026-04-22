import torch

from nexus16.amm import AssociativeMemoryModule


def test_amm_write_read_shapes_and_usage():
    torch.manual_seed(0)
    amm = AssociativeMemoryModule(n_slots=8, d_key=4, d_value=8, top_k_read=3)
    x = torch.randn(2, 8)

    slots = amm.write(x, force=True)
    value, indices, weights = amm.read(x)

    assert slots.shape == (2,)
    assert value.shape == (2, 8)
    assert indices.shape == (2, 3)
    assert weights.shape == (2, 3)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-6)
    assert amm.usage.sum().item() == 2
