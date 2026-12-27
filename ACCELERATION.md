# Tensor abduction and resident training

Existing callers keep scalar reasoning and the original training loop.
Implement a batch rule on a numeric vocabulary to opt in. The input has shape
[examples, candidates, symbols]. Return one result per candidate on the same
device, optionally with trailing target dimensions. A batch-only rule must
also work on CPU for singleton calls from metrics and scalar fallback.
If a subclass overrides only `logic_forward`, ordinary tensor search falls
back to that scalar rule. Override `logic_forward_batch` too to re-enable
batching. Resident training requires a matching batch rule.

```python
from ablkit.data import ListData
from ablkit.reasoning import KBBase, Reasoner

class Sum(KBBase):
    def logic_forward_batch(self, labels):
        return labels.sum(-1)

kb = Sum(list(range(10)))
r = Reasoner(kb, backend="tensor", dist_func="hamming")
data = ListData(X=[[0, 0]], Y=[7], pred_pseudo_label=[[3, 3]])
assert r.batch_abduce(data) == Reasoner(kb, "hamming").batch_abduce(data)
```

The tensor backend chooses CUDA when available. Set device="cpu" for a CPU run.
On Linux with nvcc on PATH or under CUDA_HOME/bin, compatible integer rules
are traced with torch.fx and fused with revision and selection. First use
compiles and caches a shared library. Unsupported expressions use separate
tensor operations. Without nvcc the backend uses PyTorch. Unsupported ordinary
search inputs fall back to scalar reasoning. Compilation errors are surfaced.
Call r.tensor_backend.clear() after changing a rule or its mapping.

For A3BL, use A3BLReasoner(kb, backend="tensor") with the ordinary
training loop. Batched single-label aggregation keeps the original top-K
ordering and multiplicities.
Use ordinary train() for mixed supervision or custom hooks. The standard batch path
accepts an optional second rule argument
containing a list of X values. GroundKB can reuse its existing tables.

## Resident training

For fixed shapes that fit on one GPU, use a plain CUDA BasicNN with one
epoch per update, identity label mapping and no transforms, custom collation,
feature extraction or checkpoint interval. Supply a SimpleBridge with the
reasoner above and a model returning ten logits per symbol.

```python
# X [B,2,...] and integer sums [B]. Hard supervision requires a compilable
# unary rule, float32 probabilities and nvcc.
history = bridge.train_resident((X, None, sums), loops=2, segment_size=256)
```

Unsolved examples are skipped. Resident training rejects unsupported hard
rules and bypasses bridge hooks and metric_list. Use val_data and
reasoning_accuracy=True for elementwise validation. Data stays on device
after staging, with a synchronization for row compaction and a CPU-generated
permutation by default to match DataLoader order.

## Multi-label A3BL

Use a binary vocabulary, a CUDA MultiLabelBasicNN with BCEWithLogitsLoss
and a model that returns one logit per concept. Only the rule depends on
the task. For example, this rule observes how many concepts are present.

```python
from ablkit.bridge import A3BLBridge
from ablkit.learning import MultiLabelABLModel
from ablkit.reasoning import A3BLReasoner

class CountKB(KBBase):
    def logic_forward_batch(self, labels):
        return labels.sum(-1)

r = A3BLReasoner(CountKB([0, 1]), backend="tensor", multi_label=True,
                 topK=1, max_revision=3, require_more_revision=3)
bridge = A3BLBridge(MultiLabelABLModel(base_model), r, [])
history = bridge.train_resident((X, None, counts), loops=10, segment_size=160)
```

X has shape [B,1,...]. A context-dependent rule accepts a second tensor
argument supplied by a fourth dataset field. For custom loops, call
`hard, soft = r.abduce_multilabel_tensor(probabilities, targets, context)`.
Sigmoid probabilities have shape [B,M]. Both outputs use -1 for unsolved
rows. With record_labels=True the history contains BCE targets under
`labels` and the selected assignments under `hard_labels`.

Top-1 evaluates distinct binary assignments on device. The denominator
counts repeated assignments at every allowed depth. Other K values,
including -1 for the full pool, batch the search and use the original
CPU heap and accumulation order. This path requires more memory. Bound
max_revision for large vocabularies of concepts. Multi-label A3BL uses
PyTorch operations and does not require nvcc.

With the extracted BDD-OIA data in examples/bdd_oia/dataset, run
`python examples/bdd_oia/main.py --a3bl --loops 10` from an installed checkout.
The example uses the existing top-1 configuration and skips checkpointing.
