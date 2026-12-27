"""Compatibility with scalar KBs and reasoners saved before tensor support."""

import pickle

import numpy as np
import pytest

from ablkit.data import ListData
from ablkit.reasoning import A3BLReasoner, KBBase, Reasoner


class SumKB(KBBase):
    def logic_forward(self, labels):
        return sum(labels)

    def logic_forward_batch(self, labels):
        return labels.sum(-1)


def examples(*targets):
    return ListData(
        X=[[0] for _ in targets],
        Y=list(targets),
        pred_pseudo_label=[[0] for _ in targets],
        pred_prob=[np.array([[0.7, 0.3]]) for _ in targets],
        gt_pseudo_label=[None for _ in targets],
    )


def tensor(kb):
    return Reasoner(kb, "hamming", backend="tensor", device="cpu")


def test_scalar_override_does_not_inherit_stale_rule():
    class Inverted(SumKB):
        def logic_forward(self, labels):
            return 1 - sum(labels)

    class Child(Inverted):
        pass

    class Updated(Child):
        def logic_forward_batch(self, labels):
            return 1 - labels.sum(-1)

    for cls in (Inverted, Child, Updated):
        kb = cls([0, 1], use_cache=False)
        fast = tensor(kb)
        expected = Reasoner(kb, "hamming").batch_abduce(examples(1))
        assert fast.batch_abduce(examples(1)) == expected == [[0]]
        assert bool(fast.tensor_backend.plans) == (cls is Updated)


def test_batch_only_float_precision():
    class FloatSum(KBBase):
        def logic_forward_batch(self, labels):
            return labels.sum(-1)

    kb = FloatSum([0.0, 0.1])
    assert kb.logic_forward([0.1]) == 0.1
    assert Reasoner(kb, "hamming").batch_abduce(examples(0.1)) == [[0.1]]
    assert tensor(kb).batch_abduce(examples(0.1)) == [[0.1]]


def test_float_vocabulary_with_integer_values_stays_floating():
    class Mean(KBBase):
        def logic_forward_batch(self, labels):
            return labels.mean(-1)

    kb = Mean([0.0, 1.0])
    assert tensor(kb).batch_abduce(examples(1)) == [[1.0]]


def test_legacy_batch_method_is_unrelated_to_scalar_api():
    class Legacy(KBBase):
        def logic_forward(self, labels):
            return sum(labels)

        def logic_forward_batch(self, labels, device, mask):
            raise AssertionError("unrelated method")

    kb = Legacy([0, 1], use_cache=False)
    assert Reasoner(kb, "hamming").batch_abduce(examples(1)) == [[1]]
    assert tensor(kb).batch_abduce(examples(1)) == [[1]]


@pytest.mark.parametrize("cls", [Reasoner, A3BLReasoner])
def test_pre_backend_pickle(cls):
    reasoner = cls(SumKB([0, 1], use_cache=False), "hamming")
    # Recreate the state written by the old constructors.
    for field in ("backend", "tensor_backend"):
        del vars(reasoner)[field]
    vars(reasoner.kb).pop("_batch_args", None)
    restored = pickle.loads(pickle.dumps(reasoner))
    data = examples(1)
    restored.batch_abduce(data)
    assert data.abduced_pseudo_label[0] == [1]
    if cls is Reasoner:
        assert restored.batch_supervised_abduce(examples(1)) == [[1]]


def test_numpy_targets_keep_scalar_comparison_in_mixed_batch():
    kb = SumKB([0, 1], max_err=1, use_cache=False)
    targets = (1, np.int64(1), np.float32(1), np.float64(1))
    expected = Reasoner(kb, "hamming").batch_abduce(examples(*targets))
    assert expected == [[0], [1], [1], [0]]
    assert tensor(kb).batch_abduce(examples(*targets)) == expected


def test_numpy_float_target_preserves_installed_numpy_promotion():
    # Python float == np.float32 uses different promotion in NumPy 1.x and 2.x.
    kb = SumKB([0.0, 0.1], max_err=0, use_cache=False)
    targets = (0.1, np.float32(0.1))
    expected = Reasoner(kb, "hamming").batch_abduce(examples(*targets))
    assert tensor(kb).batch_abduce(examples(*targets)) == expected
