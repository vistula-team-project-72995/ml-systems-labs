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
1. **Autograd is a graph plus the chain rule, and gradients must be accumulated.** In my engine every operation records
   its inputs and a small local derivative rule during the forward pass, and `backward()` walks the graph in reverse
   topological order. A node can feed several later nodes (for example `a*a + a*b + b` uses `a` twice), so gradients must
   be added with `+=` and not overwritten, and they must be reset to zero before each new backward pass in training. The
   engine matched PyTorch exactly on the lab expression and was within 2e-10 of the numerical gradient. During training it
   reproduced PyTorch's loss at every epoch (maximum difference 2.5e-15) and reached the same 97.5% test accuracy. It was
   about 2961 times slower (50.9 s against 0.017 s) because it creates a Python object and a closure for every single
   number, tens of thousands per epoch, while PyTorch runs whole tensors through a few compiled kernels.
2. **Compilation is not automatically faster.** `torch.compile` was 1.58x faster on a fused chain of elementwise
   operations, but slower than eager on the small MLP at all three batch sizes (0.65x, 0.19x and 0.78x), and its first
   call cost between 0.7 s and 9.4 s. Tracing with `torch.jit.trace` was cheap but gave only small gains (up to 1.34x).
   I did not investigate why the batch-64 compiled MLP was so much slower, but at these microsecond-scale call times,
   fixed per-call overhead is plausibly the cause. The lesson is to measure after warm-up, and to use compilation only for
   workloads that run many times and have operations that can be fused.
3. **Non-contiguous tensors can be much slower, but it depends on the operation and on which dimension is strided.** Adding
   a transposed view to a contiguous tensor was 7.46x slower (28.0 ms against 3.8 ms), while `exp` and a full `sum` on the
   same transposed view were not slower at all (1.01x and 1.00x). A row slice, whose inner dimension is still contiguous,
   cost almost nothing for add and exp (1.05x and 1.01x), a column-strided slice cost 1.1x to 1.8x, and a matmul with a
   transposed operand cost 1.2x. Calling `.contiguous()` costs about as much as one slow operation (28.8 ms here), so it
   pays for itself when the tensor is used in two or more slow operations, and not when it is used once. Checking shape,
   dtype and strides before a performance-critical operation is therefore worthwhile.
