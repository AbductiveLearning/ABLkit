import pytest
import torch

from ablkit.data import ListData
from ablkit.reasoning import KBBase, Reasoner
from ablkit.reasoning.native_cuda import CudaBackend, compile_rule, lower


class Mod(KBBase):
    def logic_forward_batch(self, x):
        return x.sum(-1) % 7


class Unsupported(KBBase):
    def logic_forward_batch(self, x):
        return x.prod(-1)


def test_integer_rule():
    s, shape = compile_rule(Mod(list(range(10))), 3, 10, "avg_confidence")
    assert not shape and "@" not in s
    assert "x[0]+x[1]+x[2]" in s and "7LL" in s


def test_tuple_rule():
    def f(x):
        a = x.bool()
        left = a[..., :3].any(-1)
        right = a[..., 3:].all(-1)
        return torch.stack((left & ~right, right), dim=-1) & left[..., None]

    body, d, vector = lower(f, 6)
    assert vector and d == 2 and "y[1]" in body


@pytest.mark.parametrize(
    "rule",
    [
        lambda x: x.sum(0),
        lambda x: x.prod(-1),
        lambda x: x[..., 0] % x[..., 1],
        lambda x: x.sum(-1) % 0,
        lambda x: x[0],
        lambda x: x[..., 0] + x,
        lambda x: x.sum(dim=-1, keepdim=True),
    ],
)
def test_reject_nonlocal_or_unsupported(rule):
    with pytest.raises(ValueError):
        lower(rule, 4)


def test_rule_cache_and_fallback():
    r = Reasoner(Unsupported([0, 1]), backend="tensor", device="cpu", dist_func="hamming")
    d = ListData(pred_pseudo_label=[[0, 0]], X=[[0, 0]], Y=[1])
    # Exercise fallback routing with CPU tensors before any CUDA binding is invoked.
    from ablkit.reasoning.batch import RevisionPlan

    engine = CudaBackend("cpu")
    plan = RevisionPlan(2, 2, 2, False, "cpu")
    assert not engine._try_rule(r, d, [0], plan, 2, 2, 2, [[]])
    assert engine.rule_fallback
    engine.clear()
    assert not engine.compiled_rules
    assert not engine.rule_fallback
    assert r.batch_abduce(d) == [[1, 1]]
