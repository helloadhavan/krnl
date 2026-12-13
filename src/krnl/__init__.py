"""krnl, A lightweight deep learning framework built on top of OpenCL for GPU acceleration. It provides a simple and efficient way to build and train neural networks using OpenCL-enabled devices."""

# Global verbosity switch. Set ``krnl.verbose = True`` to enable optional
# diagnostics from the library. It is defined before the submodule imports
# so those modules can safely read ``krnl.verbose`` during initialisation.
verbose = False

from . import nn
from . import train
from .backends.save import save
from .backends.load import load
from .backends import (
    Device,
    OpenCLBackend,
    AutoGrad,
    GradEngine,
    set_gradient_engine,
    Tensor,
    full_like,
    get_gpu_info,
    ones_like,
    rand,
    rand_like,
    zeros_like,
)

__version__ = "1.1.0"
__author__ = "Adhavan"
__email__ = "helloadhavan@gmail.com"

__all__ = [
    "Tensor",
    "Device",
    "OpenCLBackend",
    "set_gradient_engine",
    "GradEngine",
    "AutoGrad",
    "get_gpu_info",
    "ones_like",
    "zeros_like",
    "full_like",
    "rand_like",
    "rand",
    "save",
    "load",
    "nn",
    "train",
    "verbose",
]
