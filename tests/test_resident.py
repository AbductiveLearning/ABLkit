import pytest
import torch
from torch import nn

from ablkit.bridge import SimpleBridge
from ablkit.bridge.resident import stage, predict, update
from ablkit.learning import ABLModel, BasicNN
from ablkit.reasoning import KBBase, Reasoner


class Sum(KBBase):
    def logic_forward_batch(self, x):
        return x.sum(-1)


def base_model(device):
    net = nn.Linear(3, 2).to(device)
    return BasicNN(
        net,
        nn.CrossEntropyLoss(),
        torch.optim.SGD(net.parameters(), lr=0.1),
        device=device,
        batch_size=3,
    )


def test_stage():
    x = torch.randn(4, 2, 3)
    data = (x, None, torch.arange(4))
    assert stage(data, "cpu")[0] is x
    assert torch.equal(stage(([list(row) for row in x], *data[1:]), "cpu")[0], x)
    with pytest.raises(ValueError):
        stage(([[x[0]], [x[1], x[2]]], None, [1, 0]), "cpu")
    with pytest.raises(ValueError):
        Reasoner(Sum([0, 1])).abduce_tensor(x, data[-1])


def test_exact_sampling_and_filter():
    x = torch.randn(4, 2, 3)
    labels = torch.tensor([[1, 1], [-1, -1], [1, 0], [0, 0]])
    base = base_model("cpu")
    seen = []

    def capture(module, args):
        seen.append(args[0])

    base.model.register_forward_pre_hook(capture)
    torch.manual_seed(123)
    predict(base, x, False)
    seen.clear()
    update(base, x, labels, False)
    state = torch.get_rng_state()
    torch.manual_seed(123)
    list(torch.utils.data.DataLoader(range(8), batch_size=3))
    expected = list(
        torch.utils.data.DataLoader(x[[0, 2, 3]].flatten(0, 1), batch_size=3, shuffle=True)
    )
    assert torch.equal(torch.cat(seen), torch.cat(expected))
    assert torch.equal(state, torch.get_rng_state())
    update(base, x, torch.full_like(labels, -1), False)
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_resident_partial_segment():
    from ablkit.reasoning.native_cuda import find_nvcc

    if not find_nvcc():
        pytest.skip("nvcc required")
    r = Reasoner(Sum([0, 1]), backend="tensor", dist_func="hamming")
    model = ABLModel(base_model("cuda"))
    bridge = SimpleBridge(model, r, [])
    x = torch.rand(5, 2, 3, device="cuda")
    y = torch.tensor([2, 3, 0, 2, 1], device="cuda")
    data = (x, None, y)
    h = bridge.train_resident(
        data, loops=2, val_data=data, segment_size=2, record_labels=True, reasoning_accuracy=True
    )
    assert r.tensor_backend.rule_calls == 6
    assert torch.cat(h["labels"]).sum(1).tolist() == [2, -2, 0, 2, 1] * 2
    assert h["validation"][1]["reasoning_accuracy"].is_cuda
    with pytest.raises(ValueError, match="Target"):
        r.abduce_tensor(x[:, :, :2], y[:, None])


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_accuracy_rounding(device):
    from ablkit.bridge.resident import accuracy

    x = torch.arange(1536, device=device)
    assert accuracy(x < 65, torch.ones_like(x)).item() == 65 / 1536


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("k", [1, 3])
def test_resident_multilabel(k):
    from ablkit.bridge import A3BLBridge
    from ablkit.learning import MultiLabelABLModel, MultiLabelBasicNN
    from ablkit.reasoning import A3BLReasoner

    net = nn.Linear(5, 4).cuda()
    base = MultiLabelBasicNN(
        net,
        nn.BCEWithLogitsLoss(),
        torch.optim.SGD(net.parameters(), lr=0.1),
        batch_size=2,
        device="cuda",
    )
    r = A3BLReasoner(
        Sum([0, 1]),
        multi_label=True,
        topK=k,
        max_revision=4,
        require_more_revision=2,
        backend="tensor",
    )
    bridge = A3BLBridge(MultiLabelABLModel(base), r, [])
    data = (torch.rand(5, 1, 5), None, torch.tensor([1, 2, 9, 3, 4]))
    before = net.weight.detach().clone()
    h = bridge.train_resident(
        data, loops=2, segment_size=3, record_labels=True, val_data=data, reasoning_accuracy=True
    )
    assert torch.cat(h["hard_labels"]).sum(1).tolist() == [1, 2, -4, 3, 4] * 2
    assert torch.cat(h["labels"])[2].eq(-1).all()
    assert not torch.equal(before, net.weight)
    assert h["validation"][-1]["reasoning_accuracy"].is_cuda
