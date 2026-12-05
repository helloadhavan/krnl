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
)

__all__ = [
    "Tensor",
    "Device",
    "GPUArray",
    "AutoGrad",
    "OpenCLBackend",
    "GradEngine",
    "get_gpu_info",
    "ones_like",
    "zeros_like",
    "full_like",
    "rand",
    "rand_like",
]
