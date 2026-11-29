# Lab 5: Frameworks and automatic differentiation

## 1. Goal
Build a scalar reverse-mode automatic-differentiation engine from scratch, validate it against PyTorch autograd and
numerical gradients, compare its training speed with PyTorch on `make_moons`, and study how PyTorch executes models
(eager vs traced vs compiled) and what non-contiguous tensors cost.

## 2. Method
- **Engine** (`src/autograd_engine.py`): a `Value` node stores data, gradient, parent nodes and a local derivative rule.
  Add, multiply, power and ReLU (plus exp, log and sigmoid for the classifier) build the graph during the forward pass.
  `backward()` sorts the graph topologically, sets the output gradient to 1, visits nodes in reverse order and
  accumulates (`+=`) gradients.
- **Verification** (`src/verify_gradients.py`): `((a*b + c)**2).relu().sum()` in float64, compared with PyTorch autograd and
  central finite differences. Two extra expressions test an active/inactive ReLU and node reuse (gradient accumulation).
- **make_moons** (`src/train_moons.py`): 1000 samples, noise 0.1, random_state 42, 80/20 stratified split. Model
  2 -> 8 -> 1 (ReLU hidden layer, sigmoid output, BCE loss), full-batch gradient descent, 100 epochs, learning rate 2.0,
  float64, identical initial weights in both frameworks. One warm-up run, then 5 timed runs, median reported.
- **Framework study** (`src/framework_inspect.py`): autograd, `torch.fx` and TorchScript graphs of a 64-256-256-10 MLP;
  tensor shape, dtype, stride and contiguity; eager vs `torch.jit.trace` vs `torch.compile` after warm-up (median of 5
  runs); contiguous tensor vs non-contiguous views on a 4096x4096 float32 tensor.
- Machine: MacBook Pro, Apple M1 Pro, 16 GB RAM, 8 CPU cores, CPU only (no GPU), macOS. Python 3.11.8, torch 2.14.1, numpy 2.4.6, scikit-learn 1.5.0, matplotlib 3.8.4
  (full list in `results/versions.txt`). PyTorch used 6 CPU threads. Seeds fixed to 42.

## 3. Results

### 3.1 Gradient check (max absolute difference, required < 1e-6)
| expression | forward diff | engine vs torch | engine vs numeric | torch vs numeric | passed |
|---|---|---|---|---|---|
| ((a*b + c)**2).relu().sum()  [lab expression] | 0.0 | 0.0 | 1.97e-10 | 1.97e-10 | True |
| ((a*b + c).relu()**2).sum()  [active/inactive ReLU] | 4.44e-16 | 0.0 | 3.07e-11 | 3.07e-11 | True |
| (a*a + a*b + b).sum()  [node reuse / accumulation] | 2.22e-16 | 2.22e-16 | 3.56e-11 | 3.56e-11 | True |

### 3.2 make_moons: own engine vs PyTorch (median of 5 runs, 100 epochs)
| framework | median train time (s) | ms per epoch | final train loss | test accuracy | relative speed |
|---|---|---|---|---|---|
| own scalar autograd engine | 50.939 | 509.4 | 0.173435 | 0.975 | 2961x slower |
| PyTorch (nn.Module + autograd) | 0.0172 | 0.172 | 0.173435 | 0.975 | 1x |

The maximum difference between the two loss curves over all 100 epochs is 2.5e-15.
Loss curves and decision regions: `results/moons_training.png`.

### 3.3 Graph and tensor inspection
The autograd, `torch.fx` and TorchScript graphs are saved in `results/graph_inspection.txt`. The autograd graph of the
MLP is a chain SumBackward -> AddmmBackward -> ReluBackward -> AddmmBackward -> ReluBackward -> AddmmBackward, with a
transpose node and an AccumulateGrad leaf for every weight and bias.

| tensor | shape | dtype | stride | contiguous | requires_grad |
|---|---|---|---|---|---|
| input batch x | (32, 64) | float32 | (64, 1) | True | False |
| layer0.weight | (256, 64) | float32 | (64, 1) | True | True |
| layer0.bias | (256,) | float32 | (1,) | True | True |
| model output | (32, 10) | float32 | (10, 1) | True | True |
| x.t() (transpose view) | (64, 32) | float32 | (1, 64) | False | False |
| x[:, ::2] (column-strided view) | (32, 32) | float32 | (64, 2) | False | False |
| x[::2] (row-strided view) | (16, 64) | float32 | (128, 1) | False | False |
| x.t().contiguous() (copy) | (64, 32) | float32 | (32, 1) | True | False |

### 3.4 Eager vs traced vs compiled (median ms per call after warm-up)
The last column is the one-off setup cost: tracing plus 3 warm-up calls for `jit.trace`, and the first call (graph
capture and code generation) for `torch.compile`.

| case | mode | ms per call | speedup vs eager | setup / compile (s) |
|---|---|---|---|---|
| MLP 64-256-256-10, batch 1 | eager | 0.0213 | 1.00 | 0.0 |
| MLP 64-256-256-10, batch 1 | jit.trace | 0.0158 | 1.34 | 0.03 |
| MLP 64-256-256-10, batch 1 | torch.compile | 0.0327 | 0.65 | 9.40 |
| MLP 64-256-256-10, batch 64 | eager | 0.0453 | 1.00 | 0.0 |
| MLP 64-256-256-10, batch 64 | jit.trace | 0.0410 | 1.11 | 0.01 |
| MLP 64-256-256-10, batch 64 | torch.compile | 0.2336 | 0.19 | 0.96 |
| MLP 64-256-256-10, batch 1024 | eager | 0.8267 | 1.00 | 0.0 |
| MLP 64-256-256-10, batch 1024 | jit.trace | 0.7822 | 1.06 | 0.02 |
| MLP 64-256-256-10, batch 1024 | torch.compile | 1.0617 | 0.78 | 0.74 |
| 6 chained elementwise ops, 4M floats | eager | 9.9927 | 1.00 | 0.0 |
| 6 chained elementwise ops, 4M floats | jit.trace | 9.9473 | 1.00 | 0.13 |
| 6 chained elementwise ops, 4M floats | torch.compile | 6.3307 | 1.58 | 0.74 |

### 3.5 Contiguous vs non-contiguous (4096x4096 float32, median ms)
Each view is compared with a contiguous copy of the same data. The last column is the cost of making that copy.

| view | op | contiguous (ms) | view (ms) | slowdown | copy cost (ms) |
|---|---|---|---|---|---|
| x.t() (transpose) | add (view + tensor) | 3.758 | 28.049 | 7.46x | 28.82 |
| x.t() (transpose) | exp | 5.806 | 5.856 | 1.01x | 28.82 |
| x.t() (transpose) | sum (full reduction) | 0.681 | 0.679 | 1.00x | 28.82 |
| x[:, ::2] (stride 2 in inner dim) | add (view + tensor) | 1.921 | 2.313 | 1.20x | 2.00 |
| x[:, ::2] (stride 2 in inner dim) | exp | 2.930 | 3.221 | 1.10x | 2.00 |
| x[:, ::2] (stride 2 in inner dim) | sum (full reduction) | 0.364 | 0.665 | 1.83x | 2.00 |
| x[::2] (every 2nd row, inner dim contiguous) | add (view + tensor) | 1.905 | 2.009 | 1.05x | 1.78 |
| x[::2] (every 2nd row, inner dim contiguous) | exp | 2.905 | 2.939 | 1.01x | 1.78 |
| x[::2] (every 2nd row, inner dim contiguous) | sum (full reduction) | 0.368 | 0.549 | 1.49x | 1.78 |
| a.t() @ b (1024x1024 matmul) | matmul | 1.704 | 2.049 | 1.20x | n/a |

### 3.6 Short note: when does compilation help?
Compilation paid off only for the chain of six elementwise operations, where `torch.compile` was 1.58x faster than eager
(6.33 ms vs 9.99 ms per call). It fuses the chain into one loop, so the large intermediate tensors are not written to and
read back from memory six times. The one-off compile cost of 0.74 s is repaid after about 200 calls (0.74 s divided by
3.66 ms saved per call). For the small MLP, whose time is spent in matrix-multiply kernels that are already optimised,
`torch.compile` was slower than eager at every batch size, and at batch 1 it also cost 9.4 s to compile. `torch.jit.trace`
was a little faster than eager for the MLP (1.06x to 1.34x) but gave no gain on the elementwise chain. Compilation
therefore helps for long-running, repeated workloads with many small memory-bound operations that can be fused, and does
not help short-lived or tiny workloads.

## 4. Conclusions
1. **Autograd is a graph plus the chain rule, and gradients have to be accumulated.** In my engine every operation stores its inputs and a small rule for its local derivative, so the forward pass builds the graph and `backward()` walks it in reverse topological order. When a value is used more than once, like `a` in `a*a + a*b + b`, the gradient reaches it through several paths and the contributions must be added, so I used `+=` and not `=`. For the same reason the gradients have to be set to zero before every training step. The engine gave exactly the same gradients as PyTorch on the lab expression and was within 2e-10 of the numerical gradient. In training, its loss matched PyTorch at all 100 epochs (maximum difference 2.5e-15) and both reached 97.5% test accuracy. It was still about 2961 times slower (50.9 s against 0.017 s), because it creates a Python object and a closure for every single number, while PyTorch runs whole tensors through compiled kernels.
2. **Compilation is not automatically faster.** `torch.compile` made the chain of six elementwise operations 1.58x faster (6.33 ms against 9.99 ms), because the operations are fused into one loop and the intermediate tensors are not written to memory and read back each time. For the small MLP it was slower than eager at every batch size (0.65x, 0.19x and 0.78x), since the time there goes into matrix multiplications that are already optimised, so there is little to fuse. The first call also cost between 0.7 s and 9.4 s. I did not investigate why batch 64 was the worst case, but with calls of only tens of microseconds, fixed per-call overhead is a plausible reason. `torch.jit.trace` was cheap to set up but gave small gains (up to 1.34x). So compilation is worth it for workloads that run many times and have many fusable operations, and not for short runs or small models.
3. **Non-contiguous tensors can be much slower, but it depends on the operation and on how the view is strided.** Adding a transposed view to a contiguous tensor was 7.46x slower (28.0 ms against 3.8 ms), while `exp` and a full `sum` on the same transposed view were not slower (1.01x and 1.00x). A row slice, where the inner dimension is still contiguous, was almost free (1.01x to 1.05x for add and exp). A column-strided slice cost 1.1x to 1.8x, and a matmul with a transposed operand cost 1.2x. Calling `.contiguous()` costs one full copy (28.8 ms here), so it pays off only when the tensor is then used in several slow operations, not for a single use. Before a performance-critical step, it is worth checking the shape, dtype and strides of the tensors.
