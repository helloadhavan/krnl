"""Backends package for krnl."""

from .device import Device
from .grad import GradEngine, AutoGrad
from .GPU_processer import OpenCLBackend, get_gpu_info, GPUArray
from .tensor import (
    Tensor,
    full_like,
    ones_like,
    rand,
    rand_like,
    zeros_like,
    set_gradient_engine
)

__all__ = [
    "Tensor",
    "Device",
    "GPUArray",
    "AutoGrad",
    "OpenCLBackend",
    "set_gradient_engine",
    "get_gpu_info",
    "GradEngine",
    "ones_like",
    "zeros_like",
    "full_like",
    "rand_like",
    "rand",
]
