"""Scalar reverse-mode automatic differentiation engine (Lab 5, tasks 1-3).

A `Value` is one node of a computation graph. It stores
  * `data`      - the scalar computed in the forward pass,
  * `grad`      - d(output)/d(this node), filled in by `backward()`,
  * `_parents`  - the nodes this value was computed from (graph edges),
  * `_backward` - the LOCAL DERIVATIVE RULE: a closure that pushes `out.grad`
                  to the parents using the chain rule.
Every operator builds a new node in the forward pass, so the graph is constructed
dynamically (define-by-run), exactly like PyTorch's eager autograd.
"""
import math


def _noop() -> None:
    pass


class Value:
    __slots__ = ("data", "grad", "_parents", "_backward", "_op")

    def __init__(self, data, _parents=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._parents = tuple(_parents)
        self._backward = _noop
        self._op = _op

    def __repr__(self) -> str:
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g}, op='{self._op}')"

    # ------------------------------------------------------------------ forward ops
    def __add__(self, other):
        other = _as_value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():  # d(a+b)/da = 1, d(a+b)/db = 1
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = _as_value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():  # d(a*b)/da = b, d(a*b)/db = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, exponent):
        if not isinstance(exponent, (int, float)):
            raise TypeError("only constant int/float exponents are supported")
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def _backward():  # d(a^k)/da = k * a^(k-1)
            self.grad += exponent * (self.data ** (exponent - 1)) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "relu")

        def _backward():  # gradient passes only where the input was positive
            self.grad += (1.0 if out.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    # extra primitives needed for the make_moons model (sigmoid + BCE)
    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self, eps: float = 1e-12):
        x = max(self.data, eps)  # clamp like torch.nn.BCELoss to avoid log(0)
        out = Value(math.log(x), (self,), "log")

        def _backward():
            self.grad += (1.0 / x) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self):
        z = self.data
        s = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        out = Value(s, (self,), "sigmoid")

        def _backward():  # d sigmoid / dz = s (1 - s)
            self.grad += out.data * (1.0 - out.data) * out.grad

        out._backward = _backward
        return out

    # derived operators (composed from the primitives above, so they also build graph nodes)
    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-_as_value(other))

    def __rsub__(self, other):
        return _as_value(other) + (-self)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * (_as_value(other) ** -1)

    def __rtruediv__(self, other):
        return _as_value(other) * (self ** -1)

    # ---------------------------------------------------------------- backward pass
    def backward(self) -> None:
        """Reverse-mode autodiff from this node.

        1. topologically sort the graph (iterative DFS -> no recursion limit),
        2. set d(self)/d(self) = 1,
        3. visit the nodes in reverse topological order,
        4. every local rule ACCUMULATES (+=) into its parents' grads.
        """
        topo, visited = [], set()
        stack = [(self, False)]
        while stack:
            node, children_done = stack.pop()
            if children_done:
                topo.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for parent in node._parents:
                if id(parent) not in visited:
                    stack.append((parent, False))

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


def _as_value(x) -> "Value":
    return x if isinstance(x, Value) else Value(x)


def sum_values(values) -> Value:
    """n-ary sum node (the scalar-engine equivalent of `tensor.sum()`)."""
    values = list(values)
    out = Value(math.fsum(v.data for v in values), tuple(values), "sum")

    def _backward():
        for v in values:
            v.grad += out.grad

    out._backward = _backward
    return out
