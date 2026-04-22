import torch

from nexus16.hsm import HSMConfig, HolonomicSequenceModel, cayley_transform


def test_cayley_transform_is_orthogonal():
    A = torch.randn(3, 8, 8)
    A = 0.5 * (A - A.transpose(-1, -2)) * 0.01

    R = cayley_transform(A)
    eye = torch.eye(8).expand(3, -1, -1)

    assert torch.max(torch.abs(R.transpose(-1, -2) @ R - eye)).item() < 1e-4


def test_scan_forward_matches_sequential_forward():
    torch.manual_seed(0)
    hsm = HolonomicSequenceModel(
        HSMConfig(d_model=8, metric_hidden=16, scale_net_hidden=16, generator_scale=0.01)
    )
    x = torch.randn(2, 5, 8)

    sequential, _ = hsm(x)
    scan = hsm.scan_forward(x)

    assert torch.max(torch.abs(sequential - scan)).item() < 1e-4
