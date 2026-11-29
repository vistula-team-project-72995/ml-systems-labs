"""Lab 5, task 6: inspect PyTorch's graph, compare eager vs traced vs compiled execution,
and measure the cost of non-contiguous tensors.

Parts (selectable on the command line so that each can be re-run on its own):
  graph        - autograd graph, TorchScript trace graph and torch.fx graph of a small MLP
  tensors      - shape / dtype / stride / contiguity table
  exec         - eager vs torch.jit.trace vs torch.compile (after warm-up, median of 5)
  contiguity   - speed of contiguous tensors vs non-contiguous views
"""
import csv
import os
import sys
import time
import warnings

import torch
import torch.nn as nn

from common import RESULTS_DIR, median_time, set_seed

warnings.filterwarnings("ignore")


def make_model():
    set_seed(42)
    return nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10)).eval()


def write_csv(name, rows):
    with open(RESULTS_DIR / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------------ graph
def walk_autograd(fn, lines, seen, depth=0):
    if fn is None or fn in seen:
        return
    seen.add(fn)
    lines.append("  " * depth + type(fn).__name__)
    for nxt, _ in fn.next_functions:
        walk_autograd(nxt, lines, seen, depth + 1)


def part_graph():
    import torch.fx
    model = make_model()
    x = torch.randn(4, 64)
    out = model(x)
    lines = ["=== 1. Autograd graph (backward graph built by the eager forward pass; read from the loss backwards) ==="]
    walk_autograd(out.sum().grad_fn, lines, set())
    lines += ["", "=== 2. torch.fx symbolic trace (forward graph, one line per node) ==="]
    gm = torch.fx.symbolic_trace(model)
    for node in gm.graph.nodes:
        lines.append(f"{node.op:<14}{str(node.name):<10}target={node.target}  args={node.args}")
    lines += ["", "=== 3. torch.jit.trace graph (TorchScript IR) ===", str(torch.jit.trace(model, x).graph)]
    (RESULTS_DIR / "graph_inspection.txt").write_text("\n".join(lines))
    print("\n".join(lines[:25]), "\n...")


# ---------------------------------------------------------------------------- tensors
def describe(name, t):
    return dict(tensor=name, shape=tuple(t.shape), dtype=str(t.dtype).replace("torch.", ""),
                stride=tuple(t.stride()), contiguous=t.is_contiguous(), requires_grad=t.requires_grad,
                device=str(t.device))


def part_tensors():
    model = make_model()
    x = torch.randn(32, 64)
    out = model(x)
    rows = [
        describe("input batch x", x),
        describe("layer0.weight", model[0].weight),
        describe("layer0.bias", model[0].bias),
        describe("model output", out),
        describe("x.t()  (transpose view)", x.t()),
        describe("x[:, ::2]  (column-strided view)", x[:, ::2]),
        describe("x[::2]  (row-strided view)", x[::2]),
        describe("x.t().contiguous()  (copy)", x.t().contiguous()),
    ]
    write_csv("tensor_inspection.csv", rows)
    for r in rows:
        print(r)


# ---------------------------------------------------------------- eager vs trace/compile
def elementwise_chain(x):
    return torch.sigmoid(torch.tanh((x * 1.5 + 0.5).relu()) * x - 0.25) * 2.0


def bench_case(label, fn, inputs, inner, rows):
    """Time eager, jit.trace and torch.compile for one function/shape; compile cost is reported separately."""
    import torch._dynamo
    torch._dynamo.reset()
    entries = {}
    with torch.no_grad():
        entries["eager"] = (fn, 0.0)
        t0 = time.perf_counter()
        traced = torch.jit.trace(fn, inputs)
        for _ in range(3):  # TorchScript's profiling executor needs a couple of runs to optimise
            traced(*inputs)
        entries["jit.trace"] = (traced, time.perf_counter() - t0)
        try:
            compiled = torch.compile(fn)
            t0 = time.perf_counter()
            compiled(*inputs)  # first call = graph capture + code generation
            entries["torch.compile"] = (compiled, time.perf_counter() - t0)
        except Exception as exc:  # compile unsupported -> fall back to the trace result only
            print(f"torch.compile failed for {label}: {type(exc).__name__}: {str(exc)[:120]}")
        base = None
        for mode, (callable_, setup) in entries.items():
            t = median_time(lambda: callable_(*inputs), repeats=5, warmup=1, inner=inner)
            base = t if mode == "eager" else base
            rows.append(dict(case=label, mode=mode, median_ms_per_call=round(t * 1e3, 4),
                             speedup_vs_eager=round(base / t, 2), setup_or_compile_s=round(setup, 2)))
            print(rows[-1], flush=True)


def part_exec():
    print("torch.compile backend: inductor | threads:", torch.get_num_threads())
    rows = []
    model = make_model()
    for batch in (1, 64, 1024):
        x = torch.randn(batch, 64)
        bench_case(f"MLP 64-256-256-10, batch {batch}", model, (x,), inner=200 if batch < 1024 else 50, rows=rows)
        write_csv("eager_vs_compiled.csv", rows)
    x = torch.randn(4_000_000)
    bench_case("6 chained elementwise ops, 4M floats", elementwise_chain, (x,), inner=5, rows=rows)
    write_csv("eager_vs_compiled.csv", rows)


# ---------------------------------------------------------------------------- contiguity
def part_contiguity(n=4096):
    set_seed(42)
    x = torch.randn(n, n)
    views = {
        "x.t()  (transpose)": x.t(),
        "x[:, ::2]  (stride 2 in inner dim)": x[:, ::2],
        "x[::2]  (every 2nd row, inner dim contiguous)": x[::2],
    }
    ops = {
        "add (view + tensor)": lambda a, y: a + y,
        "exp": lambda a, y: torch.exp(a),
        "sum (full reduction)": lambda a, y: a.sum(),
    }
    rows = []
    for vname, view in views.items():
        ref = view.contiguous()      # same logical data, packed in memory
        y = torch.randn_like(ref)
        copy_t = median_time(lambda: view.contiguous(), repeats=5, warmup=1, inner=3)
        for oname, op in ops.items():
            t_c = median_time(lambda: op(ref, y), repeats=5, warmup=1, inner=3)
            t_v = median_time(lambda: op(view, y), repeats=5, warmup=1, inner=3)
            rows.append(dict(view=vname, is_contiguous=view.is_contiguous(), op=oname,
                             contiguous_ms=round(t_c * 1e3, 3), view_ms=round(t_v * 1e3, 3),
                             slowdown=round(t_v / t_c, 2), copy_cost_ms=round(copy_t * 1e3, 3)))
            print(rows[-1], flush=True)
    # matmul is special: BLAS takes a transpose flag, so a transposed view costs nothing extra
    a, b = torch.randn(1024, 1024), torch.randn(1024, 1024)
    t_c = median_time(lambda: a @ b, repeats=5, warmup=1, inner=3)
    t_v = median_time(lambda: a.t() @ b, repeats=5, warmup=1, inner=3)
    rows.append(dict(view="a.t() @ b  (1024x1024 matmul)", is_contiguous=a.t().is_contiguous(), op="matmul",
                     contiguous_ms=round(t_c * 1e3, 3), view_ms=round(t_v * 1e3, 3),
                     slowdown=round(t_v / t_c, 2), copy_cost_ms=0.0))
    print(rows[-1])
    write_csv("contiguity.csv", rows)


PARTS = {"graph": part_graph, "tensors": part_tensors, "exec": part_exec, "contiguity": part_contiguity}

if __name__ == "__main__":
    selected = sys.argv[1:] or list(PARTS)
    for name in selected:
        print(f"\n##### {name} #####")
        PARTS[name]()
