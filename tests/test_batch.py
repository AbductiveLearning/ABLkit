from itertools import product

import numpy as np
import pytest
import torch

from ablkit.data import ListData
from ablkit.reasoning import A3BLReasoner, CandidateBatch, GroundKB, KBBase, Reasoner


class Sum(GroundKB):
    def logic_forward(self, labels):
        return sum(labels)

    def _get_GKB(self):
        rows = sorted(
            [x for m in self.GKB_len_list for x in product(self.pseudo_label_list, repeat=m)],
            key=sum,
        )
        return rows, list(map(sum, rows))


def examples():
    rng = np.random.default_rng(2026)
    sizes = [2, 3, 2, 3, 2, 2] * 10
    p = [rng.dirichlet(np.ones(4), size=m).astype("float32") for m in sizes]
    p[0].fill(0.25)
    return ListData(
        X=[[0] * m for m in sizes],
        Y=[3, 4, 100, 6, 2, 5] * 10,
        gt_pseudo_label=[None, [1, 2, 1], None, None, None, None] * 10,
        pred_pseudo_label=[v.argmax(1).tolist() for v in p],
        pred_prob=p,
        embeddings=p,
    )


@pytest.mark.parametrize(
    "method", ["hamming", "confidence", "avg_confidence", "rejection", "similarity"]
)
@pytest.mark.parametrize("limit,extra", [(0, 0), (0.5, 1), (-1, 3)])
def test_hard(method, limit, extra):
    kb = Sum(list(range(4)), [2, 3], max_err=1)
    data = examples()
    opts = dict(
        dist_func=method,
        max_revision=limit,
        require_more_revision=extra,
        idx_to_label={i: 3 - i for i in range(4)},
    )
    ref = Reasoner(kb, **opts)
    fast = Reasoner(kb, backend="tensor", device="cpu", **opts)
    fast.tensor_backend.max_elements = 500
    assert ref.batch_abduce(data) == fast.batch_abduce(data)
    assert ref.batch_supervised_abduce(data) == fast.batch_supervised_abduce(data)
    assert set(fast.tensor_backend.cache) == {2, 3}
    fast.tensor_backend.clear()
    assert not fast.tensor_backend.cache


@pytest.mark.parametrize("k", [-1, 1, 3, 16])
def test_soft(k):
    kb = Sum(list(range(4)), [2, 3])
    data = examples()
    ref = A3BLReasoner(kb, topK=k, require_more_revision=3)
    fast = A3BLReasoner(kb, topK=k, require_more_revision=3, backend="tensor", device="cpu")
    a = ref.batch_abduce(data)
    hard = data.abduced_pseudo_label
    b = fast.batch_abduce(data)
    assert hard == data.abduced_pseudo_label
    for x, y in zip(a, b):
        assert len(x) == len(y)
        if x:
            torch.testing.assert_close(torch.stack(x), torch.stack(y), atol=1e-6, rtol=0)


class Dynamic(KBBase):
    def logic_forward(self, labels):
        return sum(labels)


def test_provider_and_fallback():
    data = examples()
    kb = Dynamic(list(range(4)))
    fallback = Reasoner(kb, backend="tensor", device="cpu")
    assert fallback.batch_abduce(data) == Reasoner(kb).batch_abduce(data)
    assert not fallback.tensor_backend.cache

    def provider(data, ids, mapping, device):
        m = len(data.pred_pseudo_label[ids[0]])
        labels = torch.tensor(list(product(mapping.values(), repeat=m)), device=device)
        targets = torch.tensor([data.Y[i] for i in ids], device=device)
        return CandidateBatch(labels.expand(len(ids), -1, -1), labels.sum(1) == targets[:, None])

    ref = Reasoner(Sum(list(range(4)), [2, 3]), dist_func="confidence")
    fast = Reasoner(
        kb, dist_func="confidence", backend="tensor", device="cpu", candidate_provider=provider
    )
    assert fast.batch_abduce(data) == [list(row) for row in ref.batch_abduce(data)]


def test_rejection_rounding():
    # Float32 addition of 0.5 would make these two costs equal.
    kb = Sum([0, 1], [2])
    p = np.array([[0.5, 0.5], [0.5000001, 0.49999988]], dtype=np.float32)
    data = ListData(X=[[0, 0]], Y=[1], pred_pseudo_label=[[0, 0]], pred_prob=[p])
    ref = Reasoner(kb, dist_func="rejection")
    fast = Reasoner(kb, dist_func="rejection", backend="tensor", device="cpu")
    assert ref.batch_abduce(data) == fast.batch_abduce(data) == [(1, 0)]


def test_custom_cost_and_order():
    data = examples()
    kb = Sum(list(range(4)), [2, 3])

    def scalar(example, candidates, indices, results):
        return [-row[0] for row in indices]

    def vectorized(batch, indices, pool):
        return -pool.labels[:, :, 0].float()

    ref = Reasoner(kb, scalar, require_more_revision=3)
    fast = Reasoner(
        kb, scalar, require_more_revision=3, backend="tensor", device="cpu", batch_cost=vectorized
    )
    assert fast.batch_abduce(data) == ref.batch_abduce(data)
    assert fast.tensor_backend.cache


def test_chunking_and_oversized_table():
    data = ListData(X=[[0, 0]] * 30, Y=[3] * 30, pred_pseudo_label=[[0, 0]] * 30)
    kb = Sum(list(range(4)), [2])
    ref = Reasoner(kb, "hamming")
    fast = Reasoner(kb, "hamming", backend="tensor", device="cpu")
    fast.tensor_backend.max_elements = 16
    assert fast.batch_abduce(data) == ref.batch_abduce(data)
    fast.tensor_backend.clear()
    fast.tensor_backend.max_elements = 4
    assert fast.batch_abduce(data) == ref.batch_abduce(data)
    assert not fast.tensor_backend.cache


def test_invalid_provider():
    data = examples()
    kb = Dynamic(list(range(4)))

    def bad(data, indices, mapping, device):
        return CandidateBatch(torch.zeros(3, 4), torch.zeros(3))

    fast = Reasoner(kb, "hamming", backend="tensor", device="cpu", candidate_provider=bad)
    with pytest.raises(ValueError, match="CandidateBatch"):
        fast.batch_abduce(data)
