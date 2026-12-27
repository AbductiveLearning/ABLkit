"""Optional batched abduction for flat categorical sequences."""

import math
from collections import defaultdict
from itertools import combinations, product
from typing import NamedTuple

import numpy as np
import torch

from .kb import GroundKB, KBBase


class RevisionPlan:
    """One reusable plan per shape, independent of predictions and targets."""

    def __init__(self, size, classes, radius, repeat, device):
        self.binary = classes == 2 and not repeat
        self.repeat = repeat
        choices = classes if repeat else classes - 1
        self.width = self.count(size, choices, radius)
        edits = np.zeros((self.width, size), dtype=bool if self.binary else np.int64)
        depths = np.zeros(self.width, dtype=np.int64)
        row = 0
        for d in range(radius + 1):
            if not choices and d:
                break
            for pos in combinations(range(size), d):
                count = choices**d
                if d:
                    if self.binary:
                        edits[row, list(pos)] = True
                    else:
                        values = list(product(range(1, choices + 1), repeat=d))
                        edits[row : row + count, list(pos)] = values
                depths[row : row + count] = d
                row += count
        self.bits = None
        if self.binary and size <= 31:
            packed = edits.astype(np.int32) @ (1 << np.arange(size, dtype=np.int32))
            self.bits = torch.as_tensor(packed, device=device)
        self.edits = torch.as_tensor(edits, device=device)
        self.depth = torch.as_tensor(depths, device=device)[None, :]

    @staticmethod
    def count(size, choices, radius):
        return sum(math.comb(size, d) * choices**d for d in range(radius + 1))

    def expand(self, pred):
        # pred is in KB vocabulary order, independent of model class indices.
        base = pred[:, None, :]
        if self.binary:
            return base.bool() ^ self.edits
        ranks = self.edits - 1
        if not self.repeat:
            # Select the nth alternative while skipping the predicted class.
            ranks = ranks + (ranks >= base)
        return torch.where(self.edits == 0, base, ranks)


def evaluate(kb, data, ids, assignments):
    """Match scalar numeric outputs with tolerance and tuple outputs exactly."""
    args = ()
    if kb._batch_args == 2:
        args = ([data.X[i] for i in ids],)
    targets = [data.Y[i] for i in ids]
    y = torch.as_tensor(np.asarray(targets), device=assignments.device)
    # KBBase._check_equal only applies max_err to Python numeric targets.
    # Preserve that distinction before tensor conversion erases scalar types.
    exact = None
    if y.ndim == 1 and kb.max_err:
        flags = [not isinstance(t, (int, float)) for t in targets]
        if any(flags):
            exact = torch.tensor(flags, device=y.device)[:, None]
    return match_targets(kb, assignments, y, args, exact)


def match_targets(kb, assignments, y, args, exact=None):
    result = kb.logic_forward_batch(assignments, *args)
    shape = (*assignments.shape[:2], *y.shape[1:])
    if not torch.is_tensor(result) or result.shape != shape or result.device != y.device:
        raise ValueError(
            "logic_forward_batch must return a tensor [B,N,*target_shape] on input device"
        )
    if result.ndim > 2:
        return (result == y[:, None]).flatten(2).all(2)
    if not result.is_floating_point() and not y.is_floating_point() and kb.max_err < 1:
        return result == y[:, None]
    close = (result.double() - y[:, None].double()).abs() <= kb.max_err
    return close if exact is None else torch.where(exact, result == y[:, None], close)


class CandidateBatch(NamedTuple):
    """Feasible assignments before revision filtering, in scalar search order.

    labels: long [batch, candidates, symbols], using model class indices.
    valid: bool [batch, candidates]. Pad with class index zero, even on empty rows.
    """

    labels: torch.Tensor
    valid: torch.Tensor


class TensorBackend:
    """Batch fixed-length groups, preserving original order and empty rows.

    Optional provider(data, indices, label_to_idx, device) returns CandidateBatch
    on device. It owns logical feasibility, not the revision budget.
    """

    compiles_rules = False

    def __init__(self, device=None, provider=None, batch_cost=None, max_elements=4300000):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.provider = provider
        self.batch_cost = batch_cost
        self.max_elements = max_elements
        self.cache = {}
        self.plans = {}

    def clear(self):
        """Invalidate tables after modifying a knowledge base or label mapping."""
        self.cache.clear()
        self.plans.clear()

    def _table(self, r, length, keys):
        # Keep at most one target set per length. Avoid caching transient predictions.
        cached = self.cache.get(length)
        if cached is not None and keys.issubset(cached[0].keys()):
            return cached
        kb = r.kb
        rows = {key: i for i, key in enumerate(keys)}
        groups = [kb._find_candidate_GKB([0] * length, key)[0] for key in rows]
        width = max(1, max(map(len, groups)))
        if width * length * len(rows) > self.max_elements:
            return None
        labels = np.zeros((len(rows), width, length), dtype=np.int64)
        valid = np.zeros((len(rows), width), dtype=bool)
        for i, group in enumerate(groups):
            if group:
                labels[i, : len(group)] = [[r.label_to_idx[x] for x in c] for c in group]
                valid[i, : len(group)] = True
        pool = CandidateBatch(
            torch.as_tensor(labels, device=self.device), torch.as_tensor(valid, device=self.device)
        )
        self.cache[length] = rows, pool
        return rows, pool

    def _dynamic(self, r):
        kb = r.kb
        return (
            self.provider is None
            and getattr(kb, "_batch_args", 0)
            and type(kb).abduce_candidates is KBBase.abduce_candidates
            and type(kb).revise_at_idx is KBBase.revise_at_idx
            and type(kb)._check_equal is KBBase._check_equal
            and type(kb)._revision is KBBase._revision
            and type(kb)._abduce_by_search is KBBase._abduce_by_search
        )

    @torch.no_grad()
    def run(self, r, data, soft=False, supervised=False):
        kb = r.kb
        if r.use_zoopt or (
            not soft
            and self.batch_cost is None
            and r.dist_func
            not in (
                "hamming",
                "confidence",
                "avg_confidence",
                "rejection",
                "similarity",
                "binary_nll",
            )
        ):
            return None
        dynamic = self._dynamic(r)
        if (
            self.provider is None
            and not dynamic
            and (
                not isinstance(kb, GroundKB)
                or type(kb).abduce_candidates is not GroundKB.abduce_candidates
            )
        ):
            return None
        if soft and (
            (r.multi_label and kb.pseudo_label_list != [0, 1])
            or r.topK == 0
            or any(i != label for i, label in r.idx_to_label.items())
        ):
            return None
        hard = [[] for _ in range(len(data))]
        targets = [[] for _ in hard]
        buckets = defaultdict(list)
        for i, pred in enumerate(data.pred_pseudo_label):
            if supervised and data.gt_pseudo_label[i]:
                hard[i] = data.gt_pseudo_label[i]
                continue
            if not isinstance(pred, (list, tuple, np.ndarray)) or not len(pred):
                return None
            if any(isinstance(x, (list, np.ndarray)) for x in pred):
                return None
            # NumPy 1.x and 2.x promote Python scalars differently when
            # comparing to float16/32. Keep those rows on the original path.
            if dynamic and isinstance(data.Y[i], np.floating) and not isinstance(data.Y[i], float):
                if soft:
                    targets[i], hard[i] = r.abduce(data[i])
                else:
                    hard[i] = r.abduce(data[i])
                continue
            buckets[len(pred)].append(i)
        for length, indices in buckets.items():
            # np.average may use pairwise summation for longer contiguous axes.
            if not soft and r.dist_func == "avg_confidence" and length >= 8:
                return None
            if not soft and self.batch_cost is None and r.dist_func == "similarity":
                if getattr(data, "embeddings", None) is None or length > 16:
                    return None
            if (
                not soft
                and self.batch_cost is None
                and r.dist_func not in ("hamming", "similarity")
            ):
                dtype = np.asarray(data.pred_prob[indices[0]]).dtype
                if dtype not in (np.float32, np.float64):
                    return None
            if dynamic:
                if not self._search(r, data, indices, length, hard, targets, soft):
                    return None
                continue
            if self.provider is None:
                if length not in kb.GKB_len_list or not kb.GKB:
                    continue
                # Python and NumPy numeric scalars can have different lookup semantics.
                keys = [(type(data.Y[i]), data.Y[i]) for i in indices]
                if len({t for t, _ in keys}) != 1:
                    return None
                keys = {y for _, y in keys}
                if len(keys) * length > self.max_elements:
                    return None
                key_type = type(data.Y[indices[0]])
                if length in self.cache and type(next(iter(self.cache[length][0]))) != key_type:
                    del self.cache[length]
                table = self._table(r, length, keys)
                if table is None:
                    return None
                rows, bank = table
                size = max(1, self.max_elements // (length * bank.labels.size(1)))
            else:
                size = 1024
            for start in range(0, len(indices), size):
                ids = indices[start : start + size]
                if self.provider is None:
                    row = torch.tensor([rows[data.Y[i]] for i in ids], device=self.device)
                    pool = CandidateBatch(
                        bank.labels.index_select(0, row), bank.valid.index_select(0, row)
                    )
                else:
                    pool = self.provider(data, ids, r.label_to_idx, self.device)
                if (
                    pool.labels.ndim != 3
                    or pool.labels.shape[::2] != (len(ids), length)
                    or pool.valid.shape != pool.labels.shape[:2]
                    or pool.labels.dtype != torch.long
                    or pool.valid.dtype != torch.bool
                ):
                    raise ValueError("Invalid CandidateBatch shape or dtype")
                if pool.labels.size(1):
                    self._reduce(r, data, ids, pool, hard, targets, soft)
        return (tuple(targets), tuple(hard)) if soft else hard

    def _search(self, r, data, indices, m, hard, targets, soft, staged=True):
        vocab = r.kb.pseudo_label_list
        n = len(vocab)
        radius = min(m, r._get_max_revision_num(r.max_revision, m))
        repeat = soft or self.batch_cost is not None
        requested = radius
        choices = n if repeat else n - 1
        width = RevisionPlan.count(m, choices, radius)
        pending = []
        oversized = width * m > self.max_elements
        if oversized:
            # Keep a prefix of complete shells. Never silently truncate a row
            # that needs deeper revisions. Bound the first pass to modest tiles.
            radius = 0
            while radius < requested:
                trial = RevisionPlan.count(m, choices, radius + 1)
                if trial * m > min(self.max_elements, 65536):
                    break
                radius += 1
            width = RevisionPlan.count(m, choices, radius)
            if radius < r.require_more_revision:
                return False
        elif (
            staged
            and not self.compiles_rules
            and not repeat
            and width > 512
            and r.require_more_revision < radius
        ):
            # Probe cheap inner shells first. A row is final only if all requested
            # extra shells are present. The remaining rows use the original limit.
            probe = 0
            while probe < requested and RevisionPlan.count(m, choices, probe + 1) <= 512:
                probe += 1
            if probe > r.require_more_revision:
                radius = probe
                width = RevisionPlan.count(m, choices, radius)
        if width * m > self.max_elements or not all(isinstance(v, (int, float)) for v in vocab):
            return False
        key = (m, n, radius, repeat)
        if key not in self.plans:
            self.plans[key] = RevisionPlan(m, n, radius, repeat, self.device)
        plan = self.plans[key]
        step = max(1, self.max_elements // (width * m))
        lookup = {v: i for i, v in enumerate(vocab)}
        identity = vocab == list(range(n)) and all(isinstance(v, int) for v in vocab)
        values = None if identity else torch.as_tensor(np.asarray(vocab), device=self.device)
        mapping = [r.label_to_idx[v] for v in vocab]
        remap = None if mapping == list(range(n)) else torch.tensor(mapping, device=self.device)
        if (
            self.compiles_rules
            and not repeat
            and radius == requested
            and identity
            and remap is None
        ):
            if self._try_rule(r, data, indices, plan, m, n, radius, hard):
                return True
        for start in range(0, len(indices), step):
            ids = indices[start : start + step]
            pred = torch.tensor(
                [[lookup[x] for x in data.pred_pseudo_label[i]] for i in ids], device=self.device
            )
            ranks = self._expand(plan, pred)
            actual = ranks.long() if values is None else values[ranks.long()]
            valid = evaluate(r.kb, data, ids, actual)
            if radius < requested:
                # Defer unresolved rows. Only oversized plans need scalar search.
                complete = (valid & (plan.depth <= radius - r.require_more_revision)).any(1)
                keep = []
                for j, ok in enumerate(complete.tolist()):
                    if ok:
                        keep.append(j)
                    elif not oversized:
                        pending.append(ids[j])
                    elif soft:
                        targets[ids[j]], hard[ids[j]] = r.abduce(data[ids[j]])
                    else:
                        hard[ids[j]] = r.abduce(data[ids[j]])
                if not keep:
                    continue
                if len(keep) != len(ids):
                    ids = [ids[j] for j in keep]
                    valid, pred, ranks, actual = valid[keep], pred[keep], ranks[keep], actual[keep]
            # Each plan column already knows the edit count. Only the soft path
            # includes no-op replacements and uses search depth instead of Hamming.
            if r.require_more_revision < radius:
                nearest = plan.depth.masked_fill(~valid, m + 1).amin(1, keepdim=True)
                valid &= plan.depth <= nearest + r.require_more_revision
            labels = actual if identity else ranks.long()
            if remap is not None:
                labels = remap[labels]
            self._finish(
                r, data, ids, labels, valid, plan.depth.expand_as(valid), hard, targets, soft
            )
        if pending:
            return self._search(r, data, pending, m, hard, targets, soft, staged=False)
        return True

    def _expand(self, plan, pred):
        return plan.expand(pred)

    def _binary_costs(self, data, ids, m):
        p = np.stack([data.pred_prob[i] for i in ids]).reshape(len(ids), m)
        return torch.as_tensor(-np.log(np.stack((1 - p, p), axis=1) + 1e-6), device=self.device)

    def _reduce(self, r, data, ids, pool, hard, targets, soft):
        labels, valid = pool
        length = labels.size(2)
        pred = torch.tensor(
            [[r.label_to_idx[x] for x in data.pred_pseudo_label[i]] for i in ids],
            device=self.device,
        )
        distance = (labels != pred[:, None]).sum(2)
        nearest = distance.masked_fill(~valid, length + 1).amin(1, keepdim=True)
        limit = r._get_max_revision_num(r.max_revision, length)
        mask = valid & (distance <= limit) & (distance <= nearest + r.require_more_revision)
        self._finish(r, data, ids, labels, mask, distance, hard, targets, soft)

    def _finish(self, r, data, ids, labels, mask, distance, hard, targets, soft):
        length = labels.size(2)
        if soft:
            self._aggregate(r, data, ids, labels, mask, hard, targets)
            return
        cost = distance.float()
        if self.batch_cost is not None:
            cost = self.batch_cost(data, ids, CandidateBatch(labels, mask))
            if cost.shape != mask.shape or not cost.is_floating_point():
                raise ValueError("batch_cost must return floating costs [B, N]")
        elif r.dist_func == "binary_nll":
            values = self._binary_costs(data, ids, length).gather(1, labels)
            cost = values.sum(2)
        elif r.dist_func == "similarity":
            cost = self._similarity(data, ids, labels)
        elif r.dist_func != "hamming":
            probs = np.stack([data.pred_prob[i] for i in ids])
            if r.dist_func != "avg_confidence":
                probs = np.clip(probs, 1e-9, 1)
            p = torch.as_tensor(probs, device=self.device)
            values = p.transpose(1, 2).gather(1, labels)
            # Keep NumPy's left-to-right arithmetic and subtraction before argmin.
            cost = values[:, :, 0]
            for j in range(1, length):
                if r.dist_func == "avg_confidence":
                    cost = cost + values[:, :, j]
                else:
                    cost = cost * values[:, :, j]
            if r.dist_func == "avg_confidence":
                cost = cost / length
            cost = 1 - cost
            if r.dist_func == "rejection":
                # NumPy adds a float64 complexity vector. A float32 addition
                # here can collapse distinct scores into a tie.
                cost = 0.5 * cost.double() + 0.5
        best = cost.masked_fill(~mask, float("inf")).argmin(1, keepdim=True)
        chosen = labels.gather(1, best.unsqueeze(2).expand(-1, -1, length)).squeeze(1)
        chosen = chosen.masked_fill(~mask.any(1, keepdim=True), -1)
        self._decode(r, ids, chosen, hard)

    @staticmethod
    def _decode(r, ids, chosen, hard):
        for i, row in zip(ids, chosen.tolist()):
            if row[0] != -1:
                decoded = [r.idx_to_label[x] for x in row]
                hard[i] = tuple(decoded) if isinstance(r.kb, GroundKB) else decoded

    def _similarity(self, data, ids, labels):
        # Compute one small cosine matrix per example in reference precision.
        # Chunk pairs so the temporary is bounded even for wide candidate pools.
        phi = np.stack([data.embeddings[i] for i in ids]).astype(float)
        phi /= np.linalg.norm(phi, axis=2, keepdims=True) + 1e-8
        sim = phi @ phi.transpose(0, 2, 1)
        return self._pair_costs(labels, sim)

    def _pair_costs(self, labels, sim):
        i, j = np.triu_indices(labels.size(2), k=1)
        pairs = torch.as_tensor(sim[:, i, j], device=self.device)
        left = torch.as_tensor(i, device=self.device)
        right = torch.as_tensor(j, device=self.device)
        intra = pairs.new_zeros(labels.shape[:2])
        inter = torch.zeros_like(intra)
        count = torch.zeros_like(intra)
        step = max(1, self.max_elements // max(1, intra.numel()))
        for start in range(0, len(i), step):
            part = slice(start, start + step)
            same = labels.index_select(2, left[part]) == labels.index_select(2, right[part])
            v = pairs[:, None, part]
            intra += (v * same).sum(2)
            inter += (v * ~same).sum(2)
            count += same.sum(2)
        return inter / (len(i) - count).clamp_min(1) - intra / count.clamp_min(1)

    @torch.no_grad()
    def multilabel(self, r, probs, y, context=None):
        """Return hard assignments and binary BCE targets, with -1 for unsolved rows."""
        if (
            not self._dynamic(r)
            or r.use_zoopt
            or not r.multi_label
            or r.kb.pseudo_label_list != [0, 1]
            or r.idx_to_label != {0: 0, 1: 1}
            or type(r.topK) is not int
            or r.topK == 0
            or r.topK < -1
            or type(r.require_more_revision) is not int
            or r.require_more_revision < 0
            or not math.isfinite(r.temperature)
            or r.temperature <= 0
        ):
            raise ValueError("Expected binary A3BL with standard revision and positive temperature")
        if (
            probs.ndim != 2
            or not probs.numel()
            or probs.dtype not in (torch.float32, torch.float64)
            or not y.ndim
            or len(y) != len(probs)
            or y.device != probs.device
            or probs.device.type != self.device.type
            or (self.device.index is not None and probs.device.index != self.device.index)
            or (context is None) != (r.kb._batch_args == 1)
            or context is not None
            and (context.ndim == 0 or len(context) != len(y) or context.device != y.device)
        ):
            raise ValueError("Expected aligned probabilities [B,M], targets and optional context")
        m = probs.size(1)
        radius = min(m, r._get_max_revision_num(r.max_revision, m))
        # Top-1 needs just the first occurrence of each candidate plus its
        # multiplicity. Other K values require the scalar heap's exact input order.
        repeat = r.topK != 1
        width = RevisionPlan.count(m, 2 if repeat else 1, radius)
        step = self.max_elements // (width * m)
        if not step:
            raise ValueError("Revision plan too large. Set a smaller max_revision.")
        key = ("multilabel", probs.device, m, radius, repeat)
        if key not in self.plans:
            plan = RevisionPlan(m, 2, radius, repeat, probs.device)
            if not repeat:
                # A d-bit change occurs C(m-d,j-d) times at revision depth j
                # because the remaining edits may reassign the original value.
                counts = [
                    [math.comb(m - d, j - d) if j >= d else 0 for d in range(radius + 1)]
                    for j in range(radius + 1)
                ]
                plan.multiplicity = torch.tensor(
                    np.cumsum(counts, axis=0), dtype=torch.double, device=probs.device
                )
            self.plans[key] = plan
        plan = self.plans[key]
        hard = torch.full_like(probs, -1, dtype=torch.long)
        soft = torch.full_like(probs, -1, dtype=torch.float32)
        for start in range(0, len(probs), step):
            sl = slice(start, start + step)
            p = probs[sl]
            labels = plan.expand((p > 0.5).long()).long()
            args = () if context is None else (context[sl],)
            valid = match_targets(r.kb, labels, y[sl], args)
            nearest = plan.depth.masked_fill(~valid, radius + 1).amin(1, keepdim=True)
            limit = (nearest + min(radius, r.require_more_revision)).clamp_max(radius)
            valid &= plan.depth <= limit
            if repeat:
                # Preserve heap ties and float32 addition order for general K.
                # Only this path needs the host aggregation used by batch_abduce.
                rows = labels.masked_fill(~valid.unsqueeze(-1), -1).cpu().numpy()
                winners = torch.full((len(rows), m), -1, dtype=torch.long)
                masses = torch.full((len(rows), m), -1, dtype=torch.float32)
                for j, (row, prob) in enumerate(zip(rows, p.cpu().numpy())):
                    choices = row[row[:, 0] >= 0]
                    if len(choices):
                        winner, mass = self._multi_heap(r, choices, prob)
                        winners[j] = torch.as_tensor(winner)
                        masses[j] = mass[0]
                hard[sl].copy_(winners)
                soft[sl].copy_(masses)
                continue
            scores = torch.bmm(labels.double(), p.double().unsqueeze(-1)).squeeze(-1)
            scores = (scores / r.temperature).masked_fill(~valid, -torch.inf)
            best, idx = scores.max(1, keepdim=True)
            missing = nearest > radius
            weights = (scores - best.masked_fill(missing, 0)).exp()
            counts = plan.multiplicity[limit, plan.depth]
            denom = (weights * counts).sum(1, keepdim=True)
            winner = labels.gather(1, idx[:, :, None].expand(-1, 1, m)).squeeze(1)
            hard[sl] = winner.masked_fill(missing, -1)
            # A single heap entry contributes its own mass, not all its copies.
            soft[sl] = (winner / denom.clamp_min(1)).float().masked_fill(missing, -1)
        return hard, soft

    @staticmethod
    def _multi_heap(r, choices, prob):
        weights = r._confidence_dist_multi_label(
            np.asarray(prob).reshape(1, -1), choices, r.temperature
        )
        top, w = r._topk(choices.tolist(), weights, r.topK)
        return top[0], r.multi_label_aggregate(top, w)

    def _aggregate(self, r, data, ids, labels, mask, hard, targets):
        # Preserve the upstream heap order, including its first-element hard label.
        # Compute probabilities with the original SciPy routine for exact tie handling.
        rows = labels.masked_fill(~mask.unsqueeze(2), -1).cpu().numpy()
        chosen, weights, active = [], [], []
        for i, row in zip(ids, rows):
            candidates = row[row[:, 0] >= 0]
            if not len(candidates):
                continue
            if r.multi_label:
                winner, targets[i] = self._multi_heap(r, candidates, data.pred_prob[i])
                hard[i] = tuple(winner) if isinstance(r.kb, GroundKB) else winner
                continue
            probs = r._confidence_dist(data.pred_prob[i], candidates, r.temperature)
            top, w = r._topk(list(map(tuple, candidates.tolist())), probs, r.topK)
            hard[i] = top[0] if isinstance(r.kb, GroundKB) else list(top[0])
            chosen.append(top)
            weights.append(w)
            active.append(i)
        if not active:
            return
        width = max(map(len, chosen))
        length = labels.size(2)
        # Bound the one-hot working set independently of the candidate table.
        step = max(1, self.max_elements // (width * length * r.class_num))
        for start in range(0, len(active), step):
            idx = active[start : start + step]
            labs = np.zeros((len(idx), width, length), dtype=np.int64)
            mass = np.zeros((len(idx), width), dtype=np.float32)
            for j in range(len(idx)):
                group = chosen[start + j]
                labs[j, : len(group)] = group
                mass[j, : len(group)] = weights[start + j]
            labs = torch.as_tensor(labs, device=self.device)
            w = torch.as_tensor(mass, device=self.device)
            result = self._marginal(labs, w, r.class_num).cpu()
            for i, row in zip(idx, result):
                targets[i] = list(row.unbind())

    def _marginal(self, labs, w, classes):
        # Keep PyTorch reduction semantics. Sequential float32 accumulation
        # can change top-K decisions after subsequent optimizer steps.
        one_hot = torch.nn.functional.one_hot(labs, classes).float()
        return (one_hot * w[:, :, None, None]).sum(1)


def build_backend(backend, device, candidate_provider, batch_cost):
    if backend == "python":
        if candidate_provider is not None or batch_cost is not None:
            raise ValueError("Batch callbacks require a tensor backend")
        return None
    if backend != "tensor":
        raise ValueError("backend must be python or tensor")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but unavailable")
        from .native_cuda import CudaBackend, find_nvcc

        if find_nvcc():
            return CudaBackend(device, candidate_provider, batch_cost)
    return TensorBackend(device, candidate_provider, batch_cost)
