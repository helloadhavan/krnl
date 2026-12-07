# Tensor

The `Tensor` class is the foundation of krnl. It stores numeric data, tracks computation history, and supports automatic differentiation through a dynamic computational graph.

**Source:** [`src/krnl/backends/tensor.py`](../src/krnl/backends/tensor.py)

## Creating Tensors

```python
from krnl import Tensor, Device, AutoGrad, set_gradient_engine

# Select the autograd engine before creating tensors.
set_gradient_engine(AutoGrad())

# From a Python list (defaults to CPU, float32)
t = Tensor([1.0, 2.0, 3.0])

# 2-D tensor
t = Tensor([[1.0, 2.0], [3.0, 4.0]])

# With gradient tracking
t = Tensor([1.0, 2.0], requires_grad=True)

# On a specific device
t = Tensor([1.0, 2.0], device=Device("GPU"))
```

## Constructor

```python
Tensor(data, device=None, requires_grad=False, _children=(), _op="")
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `data` | array-like, `Tensor`, or `GPUArray` | — | The numeric data |
| `device` | `Device` or `None` | `Device("CPU")` | Target device |
| `requires_grad` | `bool` | `False` | Whether to track gradients |
| `_children` | tuple | `()` | Parent tensors in the computation graph (internal) |
| `_op` | `str` | `""` | Operation label (internal) |

## Properties

| Property | Returns | Description |
|---|---|---|
| `shape` | `tuple` | Shape of the underlying data |
| `ndim` | `int` | Number of dimensions |
| `T` | `Tensor` | Transposed tensor (differentiable) |
| `data` | ndarray / GPUArray | Raw underlying data |
| `grad` | ndarray / GPUArray / `None` | Accumulated gradient |

## Arithmetic Operations

All arithmetic operations return a new `Tensor` and build the computation graph for autograd.

| Operation | Syntax | Notes |
|---|---|---|
| Addition | `a + b` | Supports broadcasting |
| Subtraction | `a - b` | Supports broadcasting |
| Negation | `-a` | Unary negation |
| Multiplication | `a * b` | Element-wise, supports broadcasting |
| Matrix multiply | `a @ b` | Requires 2-D tensors |
| Power | `a ** n` | `n` must be int or float |
| Absolute value | `abs(a)` | Element-wise |

All operations support reverse variants (`__radd__`, `__rsub__`, `__rmul__`) so scalars can appear on the left side.

## Activation & Math Functions

| Method | Description |
|---|---|
| `a.relu()` | `max(0, x)` element-wise |
| `a.sigmoid()` | `1 / (1 + exp(-x))` element-wise |
| `a.softmax()` | Row-wise softmax (requires 2-D tensor) |
| `a.log()` | Natural logarithm element-wise |

### Softmax

Applies the softmax function row-wise to a 2-D tensor. Each row is normalized so its elements sum to 1, using the numerically stable formulation `exp(x - max(x)) / sum(exp(x - max(x)))`.

```python
logits = Tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]], requires_grad=True)
probs = logits.softmax()
# Each row sums to 1.0
```

Supports backpropagation using the Jacobian-vector product.

### Log

Computes the natural logarithm element-wise. Useful for log-likelihood computations.

```python
t = Tensor([1.0, 2.718, 7.389], requires_grad=True)
log_t = t.log()
```

Supports backpropagation with gradient `1/x`.

## Autograd

krnl uses reverse-mode automatic differentiation. Call `.backward()` on a scalar tensor to compute gradients for all upstream tensors that have `requires_grad=True`.

```python
x = Tensor([[2.0]], requires_grad=True)
y = x ** 2 + x * 3
y.backward()

print(x.grad)  # dy/dx = 2*x + 3 = 7.0
```

### How it works

1. Each operation records its parent tensors (`_children`) and a `_backward` closure.
2. `.backward()` performs a topological sort of the graph and calls each `_backward` in reverse order.
3. Gradients are accumulated via `_accumulate_grad`, which handles the case where a tensor is used in multiple operations.
4. Broadcasted gradients are reduced to match the original tensor shape via `_reduce_broadcasted_gradient`.

### Gradient engines

The per-operation backward factories and the reverse-mode pass are provided by the tensor's `grad_engine`:

| Class | Responsibility |
|---|---|
| `GradEngine` | Default engine; inherits every operation factory from `AutoGrad` and adds `backward()`. |
| `AutoGrad` | Collection of `*_backward` closure factories used by `Tensor` operations. |

`set_gradient_engine(engine)` swaps the default engine for tensors created **after** the call:

```python
from krnl import Tensor, AutoGrad, set_gradient_engine

set_gradient_engine(AutoGrad())
# Gradient engine set to: AutoGrad

x = Tensor([[3.0]], requires_grad=True)
y = (x * x).sum()
y.backward()
print(x.grad)  # [[6.0]]
```

Pass `grad_engine=` to the `Tensor` constructor to use a specific engine for one graph instead of the global default.

### Constraints

- `.backward()` can only be called on a scalar (single-element) tensor.
- Gradient computation is not supported across different devices.
- A tensor keeps whatever engine it was created with; changing the default later does not retroactively affect it.

## Device Transfer

```python
t = Tensor([1.0, 2.0])
t.to(Device("GPU"))   # move to GPU in-place
t.to(Device("CPU"))   # move back to CPU in-place
```

## Reduction Methods

| Method | Description |
|---|---|
| `sum()` | Sum all elements, returns a scalar tensor (differentiable) |
| `mean()` | Mean of all elements, returns a scalar tensor (differentiable) |
| `item()` | Extract a Python float from a single-element tensor |

```python
t = Tensor([1.0, 2.0, 3.0], requires_grad=True)
s = t.sum()       # Tensor(data=6.0)
m = t.mean()      # Tensor(data=2.0)
v = s.item()      # 6.0 (Python float)
```

## Other Methods

| Method | Description |
|---|---|
| `reshape(shape)` | Returns a reshaped tensor (differentiable) |
| `clip(minv, maxv)` | Clamp values element-wise between `minv` and `maxv` (differentiable) |
| `detach(requires_grad=False)` | Return a new tensor disconnected from the computation graph |
| `tolist()` | Converts data to a Python list |
| `zero_grad()` | Sets `self.grad = None` |

### Clip

Clamps tensor values element-wise. Both `minv` and `maxv` can be `Tensor` objects or scalars.

```python
t = Tensor([0.1, 0.5, 0.9, 1.5], requires_grad=True)
clamped = t.clip(Tensor([0.2]), Tensor([1.0]))
# Tensor(data=[0.2, 0.5, 0.9, 1.0])
```

Supports backpropagation — gradients pass through only where the value was not clamped.

### Detach

Creates a copy of the tensor that is disconnected from the computation graph. Useful for stopping gradient flow.

```python
t = Tensor([1.0, 2.0], requires_grad=True)
d = t.detach()
print(d.requires_grad)  # False
```

## Factory Functions

These are available at the top level of the `krnl` package:

```python
from krnl import rand, ones_like, zeros_like, full_like, rand_like

t = rand((3, 4))                          # random uniform [0, 1)
t = rand((3, 4), device=Device("GPU"))    # random on GPU
t = ones_like(existing_tensor)
t = zeros_like(existing_tensor)
t = full_like(existing_tensor, 42.0)
t = rand_like(existing_tensor)
```
