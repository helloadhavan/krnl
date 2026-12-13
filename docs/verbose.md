# Verbose Mode

`krnl` stays quiet by default. A single global switch, `krnl.verbose`, enables optional
diagnostics from the library without changing any function signatures or return values.

**Source:** [`src/krnl/__init__.py`](../src/krnl/__init__.py)

## Toggling Verbose Mode

```python
import krnl

krnl.verbose = True   # enable diagnostics
krnl.verbose = False  # restore quiet defaults
```

The flag is a plain module attribute, so it can be read and written from anywhere:

```python
import krnl

if krnl.verbose:
    print("verbose is on")

print(krnl.verbose)  # False by default
```

Any value is accepted. It is evaluated for truthiness, so `krnl.verbose = 0` disables
verbose mode and `krnl.verbose = 1` enables it.

## What Gets Printed

When verbose mode is enabled, the library emits prefixed `[krnl]` messages at points that
are useful for debugging and profiling:

| Area | Message |
|---|---|
| `OpenCLBackend` | Selected OpenCL device and platform, and the programs compiled at startup |
| `Trainer.train()` | Training configuration, per-epoch timing and average loss, total step count |
| `set_gradient_engine()` | The gradient engine that was installed |
| `save()` | The type of object written and the destination path |
| `load()` | The type of object restored and the source path |

`Trainer.train()` keeps its existing `log_epochs` and `log_steps` output unchanged. Those
arguments control the user-facing training progress lines; `krnl.verbose` adds extra
library diagnostics on top of them.

## Example

```python
import krnl
from krnl import nn, AutoGrad, set_gradient_engine
from krnl.data import Dataset, DataLoader
from krnl.train import Trainer, TrainerArguments

krnl.verbose = True

set_gradient_engine(AutoGrad())
# [krnl] Gradient engine set to: AutoGrad

model = nn.Sequential(
    nn.Linear(1, 8, bias=True),
    nn.ReLU(),
    nn.Linear(8, 1, bias=True),
)

loader = DataLoader(Dataset(inputs, labels), batch_size=16, shuffle=True)
args = TrainerArguments(learning_rate=0.01, num_epochs=2)

Trainer(model, loader, args).train(log_epochs=1)
```

Example output:

```text
[krnl] Training Sequential for 2 epoch(s) (7 batch(es) per epoch)
[krnl] Optimizer: Adam, loss: MSELoss, learning rate: 0.01
Epoch [1/2], Loss: 0.8231
[krnl] Epoch 1/2 finished: 7 step(s), avg loss 0.8231, 0.01s
Epoch [2/2], Loss: 0.6114
[krnl] Epoch 2/2 finished: 7 step(s), avg loss 0.6114, 0.01s
[krnl] Training finished: 14 step(s) total
```

## Notes

- Verbose mode only controls library-generated diagnostics. Your own `print` calls are unaffected.
- The flag is process-wide and is not thread-local. Set it once at startup, or toggle it around the code you want to inspect.
- `krnl.verbose` is listed in `krnl.__all__` and documented in the [API Reference](api_reference.md).
