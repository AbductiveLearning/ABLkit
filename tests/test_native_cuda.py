import pytest
import torch

from ablkit.reasoning import KBBase, Reasoner
from ablkit.reasoning.native_cuda import choose


class Sum(KBBase):
    def logic_forward_batch(self, x):
        return x.sum(-1)


def test_single_tensor_backend(monkeypatch):
    from ablkit.reasoning import native_cuda

    kb = Sum([0, 1])
    assert Reasoner(kb).tensor_backend is None
    with pytest.raises(ValueError, match="backend"):
        Reasoner(kb, backend="unknown")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(native_cuda, "find_nvcc", lambda: None)
    assert not Reasoner(kb, backend="tensor").tensor_backend.compiles_rules
    monkeypatch.setattr(native_cuda, "find_nvcc", lambda: "nvcc")
    assert Reasoner(kb, backend="tensor").tensor_backend.compiles_rules
    assert not Reasoner(kb, backend="tensor", device="cpu").tensor_backend.compiles_rules


def test_native_buffer_checks():
    labels = torch.zeros((2, 3, 4), dtype=torch.long)
    valid = torch.ones((2, 3), dtype=torch.bool)
    with pytest.raises(ValueError, match="mask"):
        choose(labels, valid[:, :2], "confidence")
    with pytest.raises(ValueError, match="float32"):
        choose(labels, valid, "confidence", torch.rand(2, 3, 2))
    with pytest.raises(ValueError, match="Hamming"):
        choose(labels, valid, "hamming")
    with pytest.raises(ValueError, match="CUDA"):
        choose(labels, valid, "confidence", torch.rand(2, 4, 2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a3bl_marginal_matches_reference_reduction():
    from ablkit.reasoning import A3BLReasoner
    from ablkit.reasoning.native_cuda import find_nvcc

    if not find_nvcc():
        pytest.skip("nvcc required")
    kb = Sum(list(range(10)))
    r = A3BLReasoner(kb, backend="tensor", device="cuda")
    rng = torch.Generator().manual_seed(42)
    labels = torch.randint(10, (64, 16, 3), generator=rng)
    weights = torch.rand(64, 16, generator=rng).softmax(1)
    expected = torch.stack(
        [torch.stack(r.aggregate(x.tolist(), w.tolist())) for x, w in zip(labels, weights)]
    )
    actual = r.tensor_backend._marginal(labels.cuda(), weights.cuda(), 10)
    assert torch.equal(actual.cpu(), expected.cpu())
