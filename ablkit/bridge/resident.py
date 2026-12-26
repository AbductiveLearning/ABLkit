"""GPU-resident fixed-shape ABL and multi-label A3BL training."""

import numpy as np
import torch

from ..reasoning import A3BLReasoner
from ..learning import ABLModel, BasicNN, MultiLabelABLModel, MultiLabelBasicNN


def stage(data, device, validation=False):
    """Pack once. Already resident tensors are accepted without a host round trip."""
    x, truth, y = data
    if not torch.is_tensor(x):
        if not len(x) or not len(x[0]) or any(len(row) != len(x[0]) for row in x):
            raise ValueError("Expected nonempty fixed length rows")
        if torch.is_tensor(x[0][0]):
            x = torch.stack([v for row in x for v in row]).unflatten(0, (len(x), len(x[0])))
        else:
            x = torch.from_numpy(np.asarray(x))
    y = torch.as_tensor(y, device=device)
    if x.ndim < 2 or not x.numel() or not y.ndim or len(x) != len(y):
        raise ValueError("Expected nonempty X [B,M,...] and aligned Y")
    gt = torch.as_tensor(truth, device=device) if validation and truth is not None else None
    return x.to(device), gt, y


def loader_seed():
    # A DataLoader iterator consumes a base seed even for sequential prediction.
    return torch.empty((), device="cpu", dtype=torch.int64).random_()


@torch.no_grad()
def predict(base, x, binary):
    loader_seed()
    base.model.eval()
    outputs = torch.cat([base.model(batch) for batch in x.flatten(0, 1).split(base.batch_size)])
    if outputs.ndim != 2 or len(outputs) != x.size(0) * x.size(1):
        raise ValueError("Expected a vector of logits for each input")
    if binary:
        if x.size(1) != 1:
            raise ValueError("Multi-label models expect X [B,1,...]")
        return outputs.sigmoid()
    return outputs.softmax(1).unflatten(0, x.shape[:2])


def revise(reasoner, probs, y):
    return reasoner.abduce_tensor(probs, y)


def update(base, x, labels, binary):
    # Dynamic compaction synchronizes once per segment. No labels leave the device.
    keep = (labels[:, 0] >= 0).nonzero().flatten()
    if not len(keep):
        return
    if len(keep) != len(x):
        x = x.index_select(0, keep)
        labels = labels.index_select(0, keep)
    x = x.flatten(0, 1)
    labels = labels.float() if binary else labels.flatten()
    base.model.train()
    loader_seed()
    # Match RandomSampler's separate CPU generator and exact minibatch order.
    generator = torch.Generator(device="cpu").manual_seed(int(loader_seed()))
    order = torch.randperm(len(x), generator=generator, device="cpu").to(
        x.device, non_blocking=True
    )
    for idx in order.split(base.batch_size):
        out = base.model(x.index_select(0, idx))
        loss = base.loss_fn(out, labels.index_select(0, idx))
        base.optimizer.zero_grad()
        loss.backward()
        base.optimizer.step()
    if base.scheduler is not None:
        base.scheduler.step()


def accuracy(pred, truth):
    # Divide integer counts like BaseMetric. CUDA mean can multiply by a rounded
    # reciprocal, differing by one ULP for non-power-of-two symbol counts.
    hits = pred == truth
    return hits.sum().double() / torch.full(
        (), hits.numel(), device=hits.device, dtype=torch.double
    )


@torch.no_grad()
def validate(base, reasoner, val, binary, reasoning_accuracy, context=None):
    x, truth, y = val
    probs = predict(base, x, binary)
    pred = (probs > 0.5).long() if binary else probs.argmax(-1)
    metrics = {}
    if truth is not None:
        if truth.shape != pred.shape:
            raise ValueError("Validation symbols must match predicted shape")
        metrics["character_accuracy"] = accuracy(pred, truth)
    if reasoning_accuracy:
        args = () if context is None else (context,)
        result = reasoner.kb.logic_forward_batch(pred[:, None], *args)[:, 0]
        if result.shape != y.shape:
            raise ValueError("Unexpected validation rule output shape")
        metrics["reasoning_accuracy"] = accuracy(result, y)
    return metrics


def train(
    bridge,
    train_data,
    val_data,
    loops,
    segment_size,
    eval_interval,
    record_labels,
    reasoning_accuracy,
):
    base = bridge.model.base_model
    r = bridge.reasoner
    multi = type(r) is A3BLReasoner and r.multi_label
    binary = type(bridge.model) is MultiLabelABLModel
    if (
        r.tensor_backend is None
        or (not multi and not getattr(r.tensor_backend, "compiles_rules", False))
        or torch.device(base.device).type != "cuda"
        or type(bridge.model) not in (ABLModel, MultiLabelABLModel)
        or type(base) is not (MultiLabelBasicNN if binary else BasicNN)
        or binary != (multi or r.dist_func == "binary_nll")
        or base.num_epochs != 1
        or base.save_interval is not None
        or any(v is not None for v in (base.train_transform, base.test_transform, base.collate_fn))
        or hasattr(base.model, "extract_features")
    ):
        raise ValueError(
            "Resident training needs plain single-epoch CUDA BasicNN and tensor revision"
        )
    if loops < 1 or eval_interval < 1:
        raise ValueError("loops and eval_interval must be positive")

    def prepare(data, validation):
        expected = 4 if multi and r.kb._batch_args == 2 else 3
        if len(data) != expected:
            raise ValueError(f"Expected {expected} fields including any rule context")
        tensors = stage(data[:3], base.device, validation)
        context = torch.as_tensor(data[3], device=base.device) if expected == 4 else None
        if context is not None and (not context.ndim or len(context) != len(tensors[0])):
            raise ValueError("Misaligned rule context")
        return tensors, context

    (x, _, y), context = prepare(train_data, False)
    val, val_ctx = prepare(val_data, True) if val_data is not None else (None, None)
    size = bridge._resolve_segment_size(segment_size, len(x))
    if size < 1:
        raise ValueError("Empty segment")
    history = {"labels": [], "validation": []}
    if multi and record_labels:
        history["hard_labels"] = []
    for loop in range(1, loops + 1):
        for i in range(0, len(x), size):
            segment = x[i : i + size]
            probs = predict(base, segment, binary)
            if multi:
                ctx = None if context is None else context[i : i + size]
                winner, labels = r.abduce_multilabel_tensor(probs, y[i : i + size], ctx)
                if record_labels:
                    history["hard_labels"].append(winner)
            else:
                labels = revise(r, probs, y[i : i + size])
            if record_labels:
                history["labels"].append(labels)
            update(base, segment, labels, binary)
        if val is not None and (loop % eval_interval == 0 or loop == loops):
            history["validation"].append(
                validate(base, r, val, binary, reasoning_accuracy, val_ctx)
            )
    return history
