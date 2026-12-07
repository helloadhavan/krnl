# Getting Started

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the package:

```bash
pip install krnl
```

### Optional: OpenCL setup

To use the GPU backend, make sure your system has a compatible OpenCL runtime and drivers installed. The library uses [PyOpenCL](https://documen.tician.de/pyopencl/) under the hood.

## Quick Start

```python
import numpy as np
from krnl import nn, Tensor, AutoGrad, set_gradient_engine

set_gradient_engine(AutoGrad())

# Prepare data: y = 2x + 1
dx = [float(i) for i in range(10)]
dy = [float(i * 2 + 1) for i in range(10)]

# Build a simple linear model
model = nn.Linear(in_features=1, out_features=1, bias=True)

# Choose a loss function and optimizer
criterion = nn.loss.MSELoss()
optimizer = nn.optim.SGD(model._parameters.values(), learning_rate=0.01)

# Training loop
for epoch in range(100):
    total_loss = 0.0

    for x_val, y_val in zip(dx, dy):
        optimizer.zero_grad()

        x = Tensor([[x_val]])
        target = Tensor([[y_val]])

        prediction = model(x)
        loss = criterion(prediction, target)
        loss.backward()
        optimizer.step()

        total_loss += float(np.asarray(loss.data).reshape(-1)[0])

    if epoch % 20 == 0:
        print(f"epoch={epoch:03d}, loss={total_loss / len(dx):.6f}")
```

## Training on GPU

To run the same model on an OpenCL GPU, pass a `Device` when creating the model and tensors:

```python
from krnl import nn, Tensor, Device, AutoGrad, set_gradient_engine

set_gradient_engine(AutoGrad())

device = Device("GPU", device_id=0)

model = nn.Linear(in_features=1, out_features=1, bias=True, device=device)
optimizer = nn.optim.Adam(model._parameters.values(), learning_rate=0.001)
criterion = nn.loss.MSELoss()

x = Tensor([[1.0]], device=device)
target = Tensor([[3.0]], device=device)

prediction = model(x)
loss = criterion(prediction, target)
loss.backward()
optimizer.step()
```

All tensors participating in a graph must live on the same device. The autograd engine selects CPU or GPU code paths from each tensor's `device`, so no extra configuration is required beyond `device=gpu`.

If you swap the default gradient engine with `set_gradient_engine()`, call it before constructing GPU tensors — each tensor stores the engine present at construction time.

## Training with Dataset, DataLoader, and Trainer

For larger datasets you can use `Dataset`, `DataLoader`, and `Trainer` to handle mini-batch iteration and the training loop automatically:

```python
import numpy as np
from krnl import nn, Tensor, AutoGrad, set_gradient_engine
from krnl.data import Dataset, DataLoader
from krnl.train import Trainer, TrainerArguments

set_gradient_engine(AutoGrad())

# Prepare data
X = np.random.randn(100, 1).astype(np.float32)
y = (2 * X + 1 + 0.1 * np.random.randn(100, 1)).astype(np.float32)

dataset = Dataset(Tensor(X), Tensor(y))
loader  = DataLoader(dataset, batch_size=16, shuffle=True)

# Build model
model = nn.Sequential(
    nn.Linear(1, 8, bias=True),
    nn.ReLU(),
    nn.Linear(8, 1, bias=True),
)

# Configure and run training
args = TrainerArguments(
    learning_rate=0.01,
    num_epochs=50,
    optimizer="adam",
    loss_function="mse",
)

trainer = Trainer(model, loader, args)
trainer.train(log_epochs=10)
```

See [Dataset and DataLoader](data.md) and [Training](training.md) for full details.

## Saving and Loading

```python
from krnl import save, load

# Save
save(model.get_model_state_dict(), "my_model")
save(optimizer.get_state_dict(), "my_optimizer")

# Load
model_state = load("my_model")
optim_state = load("my_optimizer")

# Restore into a fresh model
new_model = nn.Linear(in_features=1, out_features=1, bias=True)
new_model.register_state_dict(model_state)
```
