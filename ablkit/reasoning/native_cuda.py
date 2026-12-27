"""Lazy, stream-aware bindings for the optional native revision kernels."""

import ctypes
import hashlib
import operator
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from typing import NamedTuple

import numpy as np
import torch

from .batch import RevisionPlan, TensorBackend


def find_nvcc():
    root = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    return shutil.which(str(root / "bin/nvcc")) or shutil.which("nvcc")


@lru_cache(maxsize=8)
def _library(major, minor, suffix=""):
    nvcc = find_nvcc()
    if not nvcc:
        raise RuntimeError("Native kernels require nvcc. Set CUDA_HOME.")
    source = Path(__file__).with_name("revision.cu")
    flags = [
        "--shared",
        "-Xcompiler=-fPIC",
        "-O3",
        "-std=c++17",
        "--fmad=false",
        f"-arch=sm_{major}{minor}",
    ]
    version = subprocess.check_output([nvcc, "--version"])
    unit = source.read_bytes() + b"\n" + suffix.encode()
    key = hashlib.sha256(unit + version + repr(flags).encode()).hexdigest()[:24]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ablkit" / "cuda"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"revision-{key}.so"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            so = Path(tmp) / "revision.so"
            source = Path(tmp) / "revision.cu"
            source.write_bytes(unit)
            result = subprocess.run(
                [nvcc, *flags, str(source), "-o", str(so)], capture_output=True, text=True
            )
            if result.returncode:
                raise RuntimeError(f"Failed to compile revision.cu: {result.stderr}")
            os.replace(so, path)
    lib = ctypes.CDLL(str(path))
    lib.expand_plan.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 4
    lib.choose.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 6
    lib.expand_plan.restype = lib.choose.restype = ctypes.c_int
    lib.similarity.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
    lib.similarity.restype = ctypes.c_int
    if suffix:
        lib.fused_search.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 7
        lib.fused_search.restype = ctypes.c_int
    return lib


def _launch(name, device, args, tensors, suffix=""):
    if device.type != "cuda":
        raise ValueError("Expected CUDA tensors")
    with torch.cuda.device(device):
        lib = _library(*torch.cuda.get_device_capability(device), suffix)
        stream = torch.cuda.current_stream(device)
        ptrs = []
        for t in tensors:
            if t is not None:
                if t.device != device or not t.is_contiguous() or not 0 < t.numel() < 2**30:
                    raise ValueError("Invalid native CUDA buffer")
                t.record_stream(stream)
            ptrs.append(t.data_ptr() if t is not None else None)
        rc = getattr(lib, name)(*args, *ptrs, stream.cuda_stream)
        if rc:
            raise RuntimeError(f"CUDA launch {name} failed with code {rc}")


def expand(plan, pred):
    b, m = pred.shape
    mode = 0 if plan.binary else (2 if plan.repeat else 1)
    if (
        pred.dtype != torch.long
        or plan.edits.shape != (plan.width, m)
        or plan.edits.dtype != (torch.bool if plan.binary else torch.long)
    ):
        raise ValueError("Invalid revision plan")
    labels = pred.new_empty((b, plan.width, m))
    _launch(
        "expand_plan",
        pred.device,
        (labels.numel(), plan.width, m, mode),
        (pred.contiguous(), plan.edits, labels),
    )
    return labels


def choose(labels, mask, method, values=None, distance=None):
    """values is [B,M,C], with negative log costs for binary_nll."""
    b, n, m = labels.shape
    mode = {"hamming": 0, "confidence": 1, "rejection": 1, "avg_confidence": 2, "binary_nll": 3}[
        method
    ]
    if labels.dtype != torch.long or mask.shape != (b, n) or mask.dtype != torch.bool:
        raise ValueError("Invalid labels or mask")
    if mode == 0:
        if distance is None or distance.shape != (b, n) or distance.dtype != torch.long:
            raise ValueError("Invalid Hamming distances")
        distance = distance.contiguous()
        c = 0
    else:
        if (
            values is None
            or values.ndim != 3
            or values.shape[:2] != (b, m)
            or values.dtype != torch.float32
        ):
            raise ValueError("Expected float32 [B,M,C] values")
        c = values.size(2)
        values = values.contiguous()
    out = labels.new_empty((b, m))
    _launch(
        "choose",
        labels.device,
        (b, n, m, c, mode),
        (labels.contiguous(), mask.contiguous(), values, distance, out),
    )
    return out


def similarity(labels, sim):
    b, n, m = labels.shape
    if labels.dtype != torch.long or sim.dtype != torch.float64 or sim.shape != (b, m, m):
        raise ValueError("Invalid similarity buffers")
    out = sim.new_empty((b, n))
    _launch(
        "similarity",
        labels.device,
        (out.numel(), n, m),
        (labels.contiguous(), sim.contiguous(), out),
    )
    return out


OPS = {
    operator.eq: "==",
    operator.ne: "!=",
    operator.lt: "<",
    operator.le: "<=",
    operator.gt: ">",
    operator.ge: ">=",
    operator.and_: "&",
    operator.or_: "|",
    operator.xor: "^",
    operator.add: "+",
    operator.sub: "-",
    operator.mod: "%",
}
MODES = {"hamming": 0, "confidence": 1, "rejection": 1, "avg_confidence": 2, "binary_nll": 3}


class Value(NamedTuple):
    items: tuple
    vector: bool
    boolean: bool


def lower(rule, m):
    """Only emit internal names, integer literals and allow-listed operators."""
    nodes = {}
    lines = []

    def read(x):
        if type(x) is int and abs(x) < 2**30:
            return Value((str(x) + "LL",), False, False)
        return nodes[x]

    def emit(items, vector=False, boolean=False):
        names = []
        for expr in items:
            name = f"v{len(lines)}"
            lines.append(f"const I {name} = {expr};")
            names.append(name)
        return Value(tuple(names), vector, boolean)

    graph = torch.fx.symbolic_trace(lambda x: rule(x)).graph
    for node in graph.nodes:
        args, kw, op = node.args, node.kwargs, node.target
        if node.op == "placeholder":
            nodes[node] = Value(tuple(f"x[{j}]" for j in range(m)), True, False)
            continue
        if node.op == "output":
            value = read(args[0])
            test = " && ".join(f"({v} == y[{i}])" for i, v in enumerate(value.items))
            return "\n".join(lines + [f"return {test};"]), len(value.items), value.vector
        if node.op not in ("call_method", "call_function"):
            raise ValueError("not a pointwise rule")
        if op is torch.stack:
            if kw.get("dim", args[1] if len(args) > 1 else 0) not in (-1, 2) or set(kw) - {"dim"}:
                raise ValueError("stack must append the result axis")
            cols = [read(x) for x in args[0]]
            if not cols or any(x.vector or x.boolean != cols[0].boolean for x in cols):
                raise ValueError("expected scalar columns of one type")
            nodes[node] = Value(tuple(x.items[0] for x in cols), True, cols[0].boolean)
            continue
        a = read(args[0])
        if op in ("sum", "any", "all", torch.sum, torch.any, torch.all):
            dim = kw.get("dim", args[1] if len(args) > 1 else None)
            if not a.vector or dim not in (-1, 2) or set(kw) - {"dim"} or len(args) > 2:
                raise ValueError("only last-axis reductions are supported")
            sign = {
                torch.sum: "+",
                "sum": "+",
                torch.any: "||",
                "any": "||",
                "all": "&&",
                torch.all: "&&",
            }[op]
            expr = sign.join(a.items)
            nodes[node] = emit([expr if sign == "+" else f"!!({expr})"], False, sign != "+")
        elif kw:
            raise ValueError("unexpected keywords")
        elif op is operator.getitem:
            index = args[1]
            if not isinstance(index, tuple) or len(index) != 2 or index[0] is not Ellipsis:
                raise ValueError("only trailing indexing is supported")
            j = index[1]
            if j is None and not a.vector:
                nodes[node] = Value(a.items, True, a.boolean)
            elif a.vector and (type(j) is int or isinstance(j, slice)) and a.items[j]:
                nodes[node] = Value(
                    a.items[j] if isinstance(j, slice) else (a.items[j],),
                    isinstance(j, slice),
                    a.boolean,
                )
            else:
                raise ValueError("unsupported indexing")
        elif op in ("bool", "long", operator.invert):
            if op is operator.invert and not a.boolean:
                raise ValueError("only boolean inversion")
            prefix = {"bool": "!!", "long": "", operator.invert: "!"}[op]
            nodes[node] = emit([prefix + x for x in a.items], a.vector, op != "long")
        elif op in OPS:
            b = read(args[1])
            if op is operator.mod and (type(args[1]) is not int or args[1] <= 0):
                raise ValueError("positive literal divisor required")
            if op in (operator.add, operator.sub) and (a.boolean or b.boolean):
                raise ValueError("boolean arithmetic")
            if a.vector != b.vector and all(type(x) is not int for x in args):
                raise ValueError("use explicit trailing-axis broadcasting")
            width = max(len(a.items), len(b.items))
            if any(len(v.items) not in (1, width) for v in (a, b)):
                raise ValueError("invalid broadcast")
            expressions = []
            for i in range(width):
                x, y = a.items[i % len(a.items)], b.items[i % len(b.items)]
                expr = f"({x} {OPS[op]} {y})"
                if op is operator.mod:
                    expr = f"(({expr}+{y})%{y})"
                expressions.append(expr)
            boolean = op in (
                operator.eq,
                operator.ne,
                operator.lt,
                operator.le,
                operator.gt,
                operator.ge,
            ) or (op in (operator.and_, operator.or_, operator.xor) and a.boolean and b.boolean)
            nodes[node] = emit(expressions, a.vector or b.vector, boolean)
        else:
            raise ValueError("unsupported rule operation")
    raise ValueError("missing rule output")


def compile_rule(kb, m, c, method):
    body, d, vector = lower(kb.logic_forward_batch, m)
    source = Path(__file__).with_name("rule.cuh").read_text()
    for name, value in dict(M=m, C=c, D=d, MODE=MODES[method], RULE=body).items():
        source = source.replace("@" + name + "@", str(value))
    return source, (d,) if vector else ()


class CudaBackend(TensorBackend):
    """Specialize tensor operations without changing the search order."""

    compiles_rules = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.compiled_rules = {}
        self.rule_calls = 0
        self.rule_fallback = None
        self.cuda_expansions = self.cuda_selections = 0
        self.cuda_similarities = 0

    def clear(self):
        super().clear()
        self.compiled_rules.clear()
        self.rule_fallback = None

    def _expand(self, plan, pred):
        self.cuda_expansions += 1
        return expand(plan, pred)

    def _pair_costs(self, labels, sim):
        if labels.size(2) > 4:
            return super()._pair_costs(labels, sim)
        self.cuda_similarities += 1
        return similarity(labels, torch.as_tensor(sim, device=self.device))

    def _finish(self, r, data, ids, labels, mask, distance, hard, targets, soft):
        length = labels.size(2)
        if not soft and self.batch_cost is None and r.dist_func != "similarity":
            p = None
            if r.dist_func == "binary_nll":
                p = self._binary_costs(data, ids, length).transpose(1, 2)
            elif r.dist_func != "hamming":
                probs = np.stack([data.pred_prob[i] for i in ids])
                if r.dist_func != "avg_confidence":
                    probs = np.clip(probs, 1e-9, 1)
                p = torch.as_tensor(probs, device=self.device)
            if p is None or (p.dtype == torch.float32 and length < 128):
                chosen = choose(labels, mask, r.dist_func, p, distance if p is None else None)
                self.cuda_selections += 1
                self._decode(r, ids, chosen, hard)
                return
        return super()._finish(r, data, ids, labels, mask, distance, hard, targets, soft)

    def _prepare_rule(self, r, m, n, width):
        if (
            r.kb._batch_args != 1
            or type(r.require_more_revision) is not int
            or r.require_more_revision < 0
            or r.dist_func not in MODES
            or not 0 <= r.kb.max_err < 1
            or width > 10000
            or not (n == 2 and m <= 31 or 2 <= n <= 16 and m <= 15)
        ):
            self.rule_fallback = "unsupported rule signature, cost or shape"
            return False
        key = (m, n, r.dist_func)
        if key not in self.compiled_rules:
            try:
                self.compiled_rules[key] = compile_rule(r.kb, m, n, r.dist_func)
            except (
                TypeError,
                ValueError,
                KeyError,
                IndexError,
                AttributeError,
                RuntimeError,
                torch.fx.proxy.TraceError,
            ) as exc:
                self.rule_fallback = str(exc)
                self.compiled_rules[key] = None
        if self.compiled_rules[key] is None:
            return False
        return self.compiled_rules[key]

    @torch.no_grad()
    def resident(self, r, probs, target):
        """Fixed-shape, identity-vocabulary hard search without host decoding."""
        n = len(r.kb.pseudo_label_list)
        binary = r.dist_func == "binary_nll"
        device = self.device
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if (
            probs.dtype != torch.float32
            or probs.device != device
            or target.device != device
            or probs.ndim != (2 if binary else 3)
            or (not binary and probs.size(-1) != n)
            or target.dtype
            not in (torch.long, torch.int, torch.bool, torch.uint8, torch.int16, torch.int8)
            or not probs.numel()
            or not target.ndim
            or len(target) != len(probs)
        ):
            raise ValueError("Expected aligned CUDA float32 probabilities and integral targets")
        m = probs.size(1)
        if (
            not self._dynamic(r)
            or self.batch_cost is not None
            or r.use_zoopt
            or r.kb.pseudo_label_list != list(range(n))
            or r.idx_to_label != dict(enumerate(range(n)))
            or m > 31
        ):
            raise ValueError("Resident search needs default revision and identity class indices")
        radius = min(m, r._get_max_revision_num(r.max_revision, m))
        width = RevisionPlan.count(m, n - 1, radius)
        compiled = self._prepare_rule(r, m, n, width)
        if not compiled:
            raise ValueError(self.rule_fallback or "Cannot compile rule")
        suffix, shape = compiled
        if target.shape[1:] != shape:
            raise ValueError("Target dimensions disagree with logic_forward_batch")
        key = (m, n, radius, False)
        if key not in self.plans:
            self.plans[key] = RevisionPlan(m, n, radius, False, device)
        if binary:
            pred = (probs > 0.5).long()
            cost = -torch.log(torch.stack((1 - probs, probs), -1) + 1e-6)
        else:
            pred = probs.argmax(-1)
            cost = None if r.dist_func == "hamming" else probs
            if r.dist_func in ("confidence", "rejection"):
                cost = probs.clamp(1e-9, 1)
        return self._launch_rule(
            r,
            self.plans[key],
            radius,
            suffix,
            pred.contiguous(),
            target.long().contiguous(),
            None if cost is None else cost.contiguous(),
        )

    def _try_rule(self, r, data, ids, plan, m, n, radius, hard):
        compiled = self._prepare_rule(r, m, n, plan.width)
        if not compiled:
            return False
        suffix, shape = compiled
        y = np.asarray([data.Y[i] for i in ids])
        if y.shape[1:] != shape or y.dtype.kind not in "biu" or y.dtype == np.uint64:
            self.rule_fallback = "unsupported target type"
            return False
        pred_np = np.asarray([data.pred_pseudo_label[i] for i in ids])
        if (
            pred_np.shape != (len(ids), m)
            or pred_np.dtype.kind not in "biu"
            or (pred_np.min() < 0 or pred_np.max() >= n)
        ):
            return False
        pred = torch.as_tensor(pred_np, dtype=torch.long, device=self.device)
        target = torch.as_tensor(y, dtype=torch.long, device=self.device)
        p = None
        if r.dist_func == "binary_nll":
            p = self._binary_costs(data, ids, m).transpose(1, 2).contiguous()
        elif r.dist_func != "hamming":
            probs = np.stack([data.pred_prob[i] for i in ids])
            if r.dist_func != "avg_confidence":
                probs = np.clip(probs, 1e-9, 1)
            p = torch.as_tensor(probs, device=self.device)
        if p is not None and (p.dtype != torch.float32 or p.shape != (len(ids), m, n)):
            self.rule_fallback = "unsupported probabilities"
            return False
        out = self._launch_rule(r, plan, radius, suffix, pred, target, p)
        self._decode(r, ids, out, hard)
        return True

    def _launch_rule(self, r, plan, radius, suffix, pred, target, p):

        m = pred.shape[1]
        if not hasattr(plan, "codes"):
            if plan.bits is not None:
                plan.codes = plan.bits.long()
            else:
                shifts = 4 * torch.arange(m, device=self.device)
                plan.codes = (plan.edits << shifts).sum(1)
        extra = r.require_more_revision if r.require_more_revision < radius else -1
        out = torch.empty_like(pred)
        _launch(
            "fused_search",
            pred.device,
            (len(pred), plan.width, extra),
            (pred, plan.codes, plan.depth, target, p, out),
            suffix,
        )
        self.rule_calls += 1
        return out
