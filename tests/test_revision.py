from itertools import product

import numpy as np
import pytest
import torch

from ablkit.data import ListData
from ablkit.reasoning import A3BLReasoner, KBBase, Reasoner
from ablkit.reasoning.batch import RevisionPlan


class Sum(KBBase):
    def logic_forward_batch(self, a):
        return a.sum(-1)


class WithInput(KBBase):
    def logic_forward_batch(self, a, x):
        bias = torch.tensor(x, device=a.device)
        return a.sum(-1) + bias[:, None]


class Pair(KBBase):
    def logic_forward_batch(self, a):
        return torch.stack((a.sum(-1), a[..., 0]), dim=-1)


def data():
    rng = np.random.default_rng(51)
    p = [rng.dirichlet([1.0, 1.0, 1.0], size=m).astype(np.float32) for m in [2, 3, 2, 3, 2, 2]]
    p[0].fill(1 / 3)
    return ListData(
        X=[0, 1, 2, 1, 2, 1],
        Y=[2, 1, 8, 4, 2, 0],
        pred_prob=p,
        pred_pseudo_label=[v.argmax(1).tolist() for v in p],
        embeddings=p,
        gt_pseudo_label=[None, [2, 1, 0], None, None, None, [0, 0]],
    )


@pytest.mark.parametrize(
    "dist", ["hamming", "confidence", "avg_confidence", "similarity", "rejection"]
)
@pytest.mark.parametrize("limit,extra", [(0, 0), (0.5, 1), (-1, 3)])
def test_order_and_revision(dist, limit, extra):
    kb = Sum([2, 0, 1])
    assert kb.logic_forward([1, 2]) == 3
    d = data()
    opts = dict(max_revision=limit, require_more_revision=extra, idx_to_label={0: 1, 1: 2, 2: 0})
    scalar = Reasoner(kb, dist, **opts)
    fast = Reasoner(kb, dist, backend="tensor", device="cpu", **opts)
    assert fast.batch_abduce(d) == scalar.batch_abduce(d)
    assert fast.batch_supervised_abduce(d) == scalar.batch_supervised_abduce(d)
    assert len(fast.tensor_backend.plans) == 2
    fast.tensor_backend.clear()
    assert not fast.tensor_backend.plans


@pytest.mark.parametrize("k", [-1, 1, 4, 16])
def test_soft_duplicates(k):
    d = data()
    kb = Sum(list(range(3)))
    opts = dict(topK=k, require_more_revision=2)
    a = A3BLReasoner(kb, **opts)
    b = A3BLReasoner(kb, backend="tensor", device="cpu", **opts)
    a.device = "cpu"
    expected = a.batch_abduce(d)
    hard = d.abduced_pseudo_label
    actual = b.batch_abduce(d)
    assert d.abduced_pseudo_label == hard
    for first, second in zip(expected, actual):
        assert len(first) == len(second)
        if first:
            torch.testing.assert_close(torch.stack(first), torch.stack(second), rtol=0, atol=1e-6)


def test_numeric_and_structured():
    for kb in (WithInput([0, 1, 2], max_err=0.25), Pair([0, 1, 2])):
        d = data()
        if isinstance(kb, Pair):
            d.Y = [(y, 1) for y in d.Y]
        else:
            d.Y = [y + 0.25 for y in d.Y]
        fast = Reasoner(kb, backend="tensor", device="cpu")
        assert fast.batch_abduce(d) == Reasoner(kb).batch_abduce(d)
        assert fast.tensor_backend.plans


def test_binary():
    d = data()
    d.pred_pseudo_label = [[0, 0], [1, 1, 0], [0, 1], [1, 0, 1], [1, 1], [1, 0]]
    d.pred_prob = [np.full((1, len(x)), 0.5, dtype=np.float32) for x in d.pred_pseudo_label]
    kb = Sum([0, 1])
    fast = Reasoner(kb, "binary_nll", backend="tensor", device="cpu")
    assert fast.batch_abduce(d) == Reasoner(kb, "binary_nll").batch_abduce(d)
    assert fast.tensor_backend.plans


@pytest.mark.parametrize("repeat", [True, False])
@pytest.mark.parametrize("n", [2, 3, 5])
def test_plan_exhaustive(n, repeat):
    from itertools import combinations

    plan = RevisionPlan(3, n, 2, repeat, "cpu")
    rows = list(product(range(n), repeat=3))
    candidates = plan.expand(torch.tensor(rows)).long().tolist()
    for row, actual in zip(rows, candidates):
        expected = []
        for d in range(3):
            for pos in combinations(range(3), d):
                for values in product(range(n), repeat=d):
                    x = list(row)
                    for j, v in zip(pos, values):
                        x[j] = v
                    if repeat or x not in expected:
                        expected.append(x)
        assert actual == expected


def test_budget_never_truncates():
    kb = Sum([0, 1])
    d = ListData(X=[[0] * 8] * 3, Y=[0, 1, 4], pred_pseudo_label=[[0] * 8] * 3)
    r = Reasoner(kb, "hamming", backend="tensor", device="cpu")
    r.tensor_backend.max_elements = 80
    assert r.batch_abduce(d) == Reasoner(kb, "hamming").batch_abduce(d)
    assert (8, 2, 1, False) in r.tensor_backend.plans


def test_staged_search_retries_only_incomplete_rows():
    class Recorded(Sum):
        calls = []

        def logic_forward_batch(self, x):
            self.calls.append(tuple(x.shape))
            return x.sum(-1)

    kb = Recorded(list(range(10)))
    d = ListData(X=[[0] * 3] * 3, Y=[0, 10, 27], pred_pseudo_label=[[0] * 3] * 3)
    r = Reasoner(kb, "hamming", backend="tensor", device="cpu")
    assert r.batch_abduce(d) == [[0, 0, 0], [1, 9, 0], [9, 9, 9]]
    assert kb.calls == [(3, 271, 3), (1, 1000, 3)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rule", [Sum, WithInput])
@pytest.mark.parametrize("dist", ["confidence", "similarity"])
def test_cuda_dispatch_matches_scalar(rule, dist):
    from ablkit.reasoning.native_cuda import find_nvcc

    if not find_nvcc():
        pytest.skip("nvcc required")
    kb = rule(list(range(3)))
    d = data()
    fast = Reasoner(kb, dist, backend="tensor", require_more_revision=2)
    original = Reasoner(kb, dist, require_more_revision=2)
    assert fast.batch_abduce(d) == original.batch_abduce(d)
    engine = fast.tensor_backend
    if rule is Sum and dist == "confidence":
        assert engine.rule_calls
    elif dist == "similarity":
        assert engine.cuda_similarities
    else:
        assert engine.cuda_expansions and engine.cuda_selections


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("k", [1, 3, 16, -1])
@pytest.mark.parametrize("extra", [0, 1, 3])
def test_multilabel_matches_scalar(k, extra, device):
    p = torch.tensor(
        [[0.5, 0.5, 0.5, 0.5], [0.1, 0.8, 0.4, 0.3], [0.4, 0.6, 0.1, 0.9], [0.7, 0.2, 0.9, 0.1]]
    )
    y = torch.tensor([[1, 0], [2, 1], [2, 0], [7, 0]])
    d = ListData(
        X=[[0]] * len(p),
        Y=list(map(tuple, y.tolist())),
        pred_prob=list(p[:, None].numpy()),
        pred_pseudo_label=(p > 0.5).long().tolist(),
    )
    opts = dict(
        multi_label=True, topK=k, temperature=0.7, max_revision=3, require_more_revision=extra
    )
    kb = Pair([0, 1])
    expected = A3BLReasoner(kb, **opts).batch_abduce(d)
    hard = d.abduced_pseudo_label
    r = A3BLReasoner(kb, backend="tensor", device=device, **opts)
    actual = r.batch_abduce(d)
    assert r.tensor_backend.plans and hard == d.abduced_pseudo_label
    r.tensor_backend.max_elements = 4 * RevisionPlan.count(4, 1 if k == 1 else 2, 3)
    winners, targets = r.abduce_multilabel_tensor(p.to(device), y.to(device))
    assert winners.device.type == targets.device.type == device
    for i, row in enumerate(expected):
        assert winners[i].tolist() == (hard[i] or [-1] * 4)
        if row:
            assert torch.equal(row[0], actual[i][0])
            assert torch.equal(row[0], targets[i].cpu())
        else:
            assert not actual[i] and (targets[i] == -1).all()


def test_multilabel_context_and_plan_bound():
    class Offset(KBBase):
        def logic_forward_batch(self, x, context):
            return x.sum(-1) + context[:, None]

    r = A3BLReasoner(
        Offset([0, 1]),
        multi_label=True,
        topK=1,
        max_revision=1,
        backend="tensor",
        device="cpu",
        require_more_revision=1,
    )
    p = torch.full((2, 35), 0.75)
    y = torch.tensor([35, 36])
    ctx = torch.tensor([0, 1])
    hard, soft = r.abduce_multilabel_tensor(p, y, ctx)
    assert hard.eq(1).all()
    # At depths 0 and 1 the unmodified prediction occurs 1 + 35 times.
    assert torch.equal(soft, torch.full_like(p, 1 / 36))
    with pytest.raises(ValueError, match="aligned"):
        r.abduce_multilabel_tensor(p, y)
    r.tensor_backend.max_elements = 1
    with pytest.raises(ValueError, match="plan too large"):
        r.abduce_multilabel_tensor(p, y, ctx)
