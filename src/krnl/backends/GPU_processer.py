from __future__ import annotations

import krnl
import numbers
import numpy as np
import pyopencl as cl
import pyopencl.array as cl_array

try:
    import pyclblast
except ImportError:
    pyclblast = None

from .kernels import (
    ELEMENTWISE_KERNEL,
    MATMUL_KERNEL,
    TRANSPOSE_KERNEL,
    ELEMENTWISE_SCALER_KERNELS,
    SOFTMAX_KERNEL,
    INDEX_KERNEL,
    SILIDING_KERNEL
)


def get_gpu_info():
    """
    Return information about all available OpenCL GPUs.
    """

    result = []

    for platform in cl.get_platforms():
        devices = platform.get_devices(
            device_type=cl.device_type.GPU
        )

        for device in devices:
            result.append(
                {
                    "platform": platform.name,
                    "device": device.name,
                    "max_compute_units": (
                        device.max_compute_units
                    ),
                    "max_work_group_size": (
                        device.max_work_group_size
                    ),
                    "global_mem_size": device.global_mem_size,
                    "local_mem_size": device.local_mem_size,
                    "max_clock_frequency": (
                        device.max_clock_frequency
                    ),
                }
            )

    return result


class _KernelProxy:
    """
    Cache-backed stand-in for a built ``cl.Program``.

    Accessing ``program.kernel_name`` in pyopencl builds a brand new,
    independent ``cl.Kernel`` object on every attribute access and emits
    a ``RepeatedKernelRetrieval`` warning. This proxy resolves each
    kernel exactly once and returns the same instance afterwards, so a
    kernel can be launched repeatedly at no retrieval cost.
    """

    __slots__ = ("_program", "_cache", "_prefix")

    def __init__(self, program, cache, prefix):
        self._program = program
        self._cache = cache
        self._prefix = prefix

    def __getattr__(self, name):
        key = f"{self._prefix}.{name}"
        kernel = self._cache.get(key)

        if kernel is None:
            kernel = cl.Kernel(self._program, name)
            self._cache[key] = kernel

        return kernel


class OpenCLBackend:
    """
    OpenCL backend.

    GPUArray uses this class for memory allocation and
    kernel execution.
    """

    _instances = {}

    @classmethod
    def instance(cls, device_id=0):
        if device_id not in cls._instances:
            cls._instances[device_id] = cls(device_id)

        return cls._instances[device_id]

    def __init__(self, device_id=0):
        self.context, self.device = self._create_context(
            device_id
        )

        self.queue = cl.CommandQueue(self.context)

        elementwise_program = cl.Program(
            self.context,
            ELEMENTWISE_KERNEL,
        ).build()

        matmul_program = cl.Program(
            self.context,
            MATMUL_KERNEL,
        ).build()

        transpose_program = cl.Program(
            self.context,
            TRANSPOSE_KERNEL,
        ).build()

        elementwise_scaler_program = cl.Program(
            self.context,
            ELEMENTWISE_SCALER_KERNELS
        ).build()

        softmax_program = cl.Program(
            self.context,
            SOFTMAX_KERNEL,
        ).build()

        index_program = cl.Program(
            self.context,
            INDEX_KERNEL,
        ).build()

        sliding_kernels_program = cl.Program(
            self.context,
            SILIDING_KERNEL,
        ).build()

        self.programs = {
            "elementwise": elementwise_program,
            "matmul": matmul_program,
            "transpose": transpose_program,
            "elementwise_scaler": elementwise_scaler_program,
            "softmax": softmax_program,
            "index": index_program,
            "slide": sliding_kernels_program,
        }

        self._kernels = {}

        self.elementwise_program = _KernelProxy(
            elementwise_program, self._kernels, "elementwise"
        )
        self.matmul_program = _KernelProxy(
            matmul_program, self._kernels, "matmul"
        )
        self.transpose_program = _KernelProxy(
            transpose_program, self._kernels, "transpose"
        )
        self.elementwise_scaler_program = _KernelProxy(
            elementwise_scaler_program,
            self._kernels,
            "elementwise_scaler",
        )
        self.softmax_program = _KernelProxy(
            softmax_program, self._kernels, "softmax"
        )
        self.index_program = _KernelProxy(
            index_program, self._kernels, "index"
        )

        self.sliding_program = _KernelProxy(
            sliding_kernels_program, self._kernels, "slide"
        )

        if krnl.verbose:
            print(
                f"[krnl] OpenCL device: {self.device.name} "
                f"({self.device.platform.name})"
            )
            print(
                f"[krnl] Built {len(self.programs)} OpenCL program(s): "
                f"{', '.join(self.programs)}"
            )

    @staticmethod
    def _create_context(device_id):
        platforms = cl.get_platforms()
        devices = []

        for platform in platforms:
            devices.extend(
                platform.get_devices(
                    device_type=cl.device_type.GPU
                )
            )

        if not devices:
            raise RuntimeError(
                "No OpenCL GPU was found."
            )

        if device_id < 0 or device_id >= len(devices):
            raise ValueError(
                f"Invalid GPU device_id={device_id}. "
                f"Available GPUs: {len(devices)}."
            )

        device = devices[device_id]
        context = cl.Context(devices=[device])

        return context, device

    def _kernel(self, program_name: str, kernel_name: str):
        """
        Return a cached ``cl.Kernel`` for *program_name*/*kernel_name*.
        """
        key = f"{program_name}.{kernel_name}"
        kernel = self._kernels.get(key)

        if kernel is None:
            kernel = cl.Kernel(
                self.programs[program_name],
                kernel_name,
            )
            self._kernels[key] = kernel

        return kernel

    def _execute_kernel(self, kernel_name: str):
        """Return the cached kernel for a ``"program.kernel"`` key."""
        program_name, name = kernel_name.split(".", 1)

        return self._kernel(program_name, name)

    def upload(self, data):
        data = np.asarray(data, dtype=np.float32)
        if data.ndim > 0:
            data = np.ascontiguousarray(data)

        return cl_array.to_device(
            self.queue,
            data,
        )

    def empty(self, shape):
        return cl_array.empty(
            self.queue,
            shape,
            dtype=np.float32,
        )

    def zeros(self, shape):
        out = cl_array.empty(
            self.queue,
            shape,
            dtype=np.float32,
        )

        self.elementwise_program.fill_f32(
            self.queue,
            self._global_size(out.size),
            None,
            out.data,
            np.float32(0),
            np.uint32(out.size),
        )

        return out

    def ones(self, shape):
        out = cl_array.empty(
            self.queue,
            shape,
            dtype=np.float32,
        )

        self.elementwise_program.fill_f32(
            self.queue,
            self._global_size(out.size),
            None,
            out.data,
            np.float32(1),
            np.uint32(out.size),
        )

        return out

    def _validate_array(self, value, name="value"):
        if isinstance(value, GPUArray):
            value = value.array

        if not isinstance(value, cl_array.Array):
            raise TypeError(
                f"{name} must be a GPUArray or "
                f"pyopencl.array.Array got {type(value)}"
            )

        if value.dtype != np.dtype(np.float32):
            raise TypeError(
                f"{name} must have dtype float32"
            )

        return value

    def _validate_binary_inputs(self, a, b):
        a = self._validate_array(a, "a")
        b = self._validate_array(b, "b")

        if a.queue.context != b.queue.context:
            raise ValueError(
                "Arrays must use the same OpenCL context."
            )

        return a, b

    @staticmethod
    def _global_size(size):
        return (int(size),)

    @staticmethod
    def _broadcast_plan(a_shape, b_shape):
        """
        Compute the broadcast output shape and per-operand strides.

        Follows NumPy broadcasting rules: shapes are aligned on the
        trailing dimension, and a size of 1 (or a missing dimension)
        is broadcast to the other operand's size.

        Returns
        -------
        (out_shape, a_strides, b_strides) where the strides are in
        element units, padded to ``out_ndim`` and with 0 for axes
        that are broadcast.
        """
        a_shape = tuple(a_shape)
        b_shape = tuple(b_shape)
        ndim = max(len(a_shape), len(b_shape))

        a_padded = (1,) * (ndim - len(a_shape)) + a_shape
        b_padded = (1,) * (ndim - len(b_shape)) + b_shape

        out_shape = []
        for a_dim, b_dim in zip(a_padded, b_padded):
            if a_dim == b_dim or b_dim == 1:
                out_shape.append(a_dim)
            elif a_dim == 1:
                out_shape.append(b_dim)
            else:
                raise ValueError(
                    f"Shapes are not broadcastable: "
                    f"{a_shape} vs {b_shape}"
                )

        out_shape = tuple(out_shape)

        def _strides(shape):
            strides = [0] * ndim
            stride = 1
            for axis in range(ndim - 1, -1, -1):
                if shape[axis] == 1 and out_shape[axis] != 1:
                    strides[axis] = 0
                elif shape[axis] == 1 and out_shape[axis] == 1:
                    strides[axis] = 0
                else:
                    strides[axis] = stride
                stride *= shape[axis]
            return strides

        return out_shape, _strides(a_padded), _strides(b_padded)

    def _broadcast_binary(self, a, b, kernel_name):
        """
        Run a broadcasting element-wise kernel for ``a OP b``.
        """
        a, b = self._validate_binary_inputs(a, b)

        out_shape, a_strides, b_strides = self._broadcast_plan(
            a.shape, b.shape
        )

        out = cl_array.empty(
            self.queue,
            out_shape,
            dtype=np.float32,
        )

        ndim = len(out_shape)

        # Empty arrays have nothing to compute.
        if out.size == 0:
            return out

        out_shape_buf = cl_array.to_device(
            self.queue,
            np.asarray(out_shape, dtype=np.uint32),
        )
        a_strides_buf = cl_array.to_device(
            self.queue,
            np.asarray(a_strides, dtype=np.uint32),
        )
        b_strides_buf = cl_array.to_device(
            self.queue,
            np.asarray(b_strides, dtype=np.uint32),
        )

        getattr(self.elementwise_program, kernel_name)(
            self.queue,
            self._global_size(out.size),
            None,
            a.data,
            b.data,
            out.data,
            np.uint32(out.size),
            np.uint32(ndim),
            out_shape_buf.data,
            a_strides_buf.data,
            b_strides_buf.data,
        )

        return out

    def add(self, a, b):
        return self._broadcast_binary(a, b, "add_bcast_f32")

    def sub(self, a, b):
        return self._broadcast_binary(a, b, "sub_bcast_f32")

    def mul(self, a, b):
        return self._broadcast_binary(a, b, "mul_bcast_f32")

    def div(self, a, b):
        return self._broadcast_binary(a, b, "div_bcast_f32")

    def neg(self, a):
        a = self._validate_array(a)
        out = cl_array.empty_like(a)

        self.elementwise_program.neg_f32(
            self.queue,
            self._global_size(a.size),
            None,
            a.data,
            out.data,
            np.uint32(a.size),
        )

        return out

    def abs(self, a):
        a = self._validate_array(a)
        out = cl_array.empty_like(a)

        self.elementwise_program.abs_f32(
            self.queue,
            self._global_size(a.size),
            None,
            a.data,
            out.data,
            np.uint32(a.size),
        )

        return out

    def power(self, a, exponent):
        a = self._validate_array(a)
        out = cl_array.empty_like(a)

        self.elementwise_program.pow_f32(
            self.queue,
            self._global_size(a.size),
            None,
            a.data,
            out.data,
            np.float32(exponent),
            np.uint32(a.size),
        )

        return out

    def log(self, a):
        a = self._validate_array(a)
        out = cl_array.empty_like(a)

        self.elementwise_program.log_f32(
            self.queue,
            self._global_size(a.size),
            None,
            a.data,
            out.data,
            np.uint32(a.size),
        )

        return out

    def mul_scalar(self, a, scalar):
        a = self._validate_array(a, "a")

        out = cl_array.empty_like(a)

        self.elementwise_program.mul_scalar_f32(
            self.queue,
            self._global_size(a.size),
            None,
            a.data,
            np.float32(scalar),
            out.data,
            np.uint32(a.size),
        )

        return out

    def add_scalar(self, a, scalar):
        a = self._validate_array(a, "a")

        out = cl_array.empty_like(a)

        self.elementwise_scaler_program.add_scalar_f32(
            self.queue,
            self._global_size(a.size),
            None,
            a.data,
            np.float32(scalar),
            out.data,
            np.uint32(a.size),
        )

        return out

    def sub_scalar(self, a, scalar):
        a = self._validate_array(a, "a")

        out = cl_array.empty_like(a)

        self.elementwise_scaler_program.sub_scalar_f32(
            self.queue,
            self._global_size(a.size),
            None,
            a.data,
            np.float32(scalar),
            out.data,
            np.uint32(a.size),
        )

        return out

    def div_scalar(self, a, scalar):
        a = self._validate_array(a, "a")

        out = cl_array.empty_like(a)

        self.elementwise_scaler_program.div_scalar_f32(
            self.queue,
            self._global_size(a.size),
            None,
            a.data,
            np.float32(scalar),
            out.data,
            np.uint32(a.size),
        )

        return out

    def relu(self, a):
        a = self._validate_array(a)
        out = cl_array.empty_like(a)

        self.elementwise_program.relu_f32(
            self.queue,
            self._global_size(a.size),
            None,
            a.data,
            out.data,
            np.uint32(a.size),
        )

        return out

    def sigmoid(self, a):
        a = self._validate_array(a)
        out = cl_array.empty_like(a)

        self.elementwise_program.sigmoid_f32(
            self.queue,
            self._global_size(a.size),
            None,
            a.data,
            out.data,
            np.uint32(a.size),
        )

        return out

    def fill(self, shape, value):
        out = cl_array.empty(
            self.queue,
            shape,
            dtype=np.float32,
        )

        self.elementwise_program.fill_f32(
            self.queue,
            self._global_size(out.size),
            None,
            out.data,
            np.float32(value),
            np.uint32(out.size),
        )

        return out

    def add_row_bias(self, matrix, bias):
        """
        Add a vector bias to every row.

        matrix shape: (rows, columns)
        bias shape:   (columns,)
        """

        matrix = self._validate_array(matrix, "matrix")
        bias = self._validate_array(bias, "bias")

        if matrix.ndim != 2:
            raise ValueError(
                "matrix must be 2-dimensional"
            )

        if bias.ndim != 1:
            raise ValueError(
                "bias must be 1-dimensional"
            )

        rows, columns = matrix.shape

        if bias.shape != (columns,):
            raise ValueError(
                f"Expected bias shape {(columns,)}, "
                f"got {bias.shape}"
            )

        out = cl_array.empty_like(matrix)

        self.elementwise_program.add_row_bias_f32(
            self.queue,
            self._global_size(matrix.size),
            None,
            matrix.data,
            bias.data,
            out.data,
            np.uint32(rows),
            np.uint32(columns),
        )

        return out

    def sum_to_row(self, matrix):
        """
        Sum a matrix across rows.

        Input:  (rows, columns)
        Output: (columns,)
        """

        matrix = self._validate_array(matrix, "matrix")

        if matrix.ndim != 2:
            raise ValueError(
                "matrix must be 2-dimensional"
            )

        rows, columns = matrix.shape

        out = cl_array.empty(
            self.queue,
            (columns,),
            dtype=np.float32,
        )

        self.elementwise_program.sum_to_row_f32(
            self.queue,
            (int(columns),),
            None,
            matrix.data,
            out.data,
            np.uint32(rows),
            np.uint32(columns),
        )

        return out

    def softmax(self, a):
        a = self._validate_array(a)

        if a.ndim != 2:
            raise ValueError(
                "softmax currently supports 2-D arrays only"
            )

        rows, cols = a.shape
        out = cl_array.empty_like(a)

        self.softmax_program.softmax_f32(
            self.queue,
            (int(rows),),
            None,
            a.data,
            out.data,
            np.uint32(rows),
            np.uint32(cols),
        )

        return out

    def index_select(self, a, indices):
        """
        Gather rows from a 2-D array by integer indices.

        Parameters
        ----------
        a : cl_array.Array
            Source 2-D array of shape (rows, cols).
        indices : numpy.ndarray
            1-D integer array of row indices to select.

        Returns
        -------
        cl_array.Array
            Output array of shape (len(indices), cols).
        """
        a = self._validate_array(a)

        if a.ndim != 2:
            raise ValueError(
                "index_select currently supports 2-D arrays only"
            )

        indices_np = np.asarray(indices, dtype=np.int32)
        num_indices = len(indices_np)
        cols = a.shape[1]

        indices_buf = cl_array.to_device(
            self.queue, indices_np
        )

        out = cl_array.empty(
            self.queue,
            (num_indices, cols),
            dtype=np.float32,
        )

        total = num_indices * cols

        self.index_program.index_select_f32(
            self.queue,
            (int(total),),
            None,
            a.data,
            indices_buf.data,
            out.data,
            np.uint32(num_indices),
            np.uint32(cols),
        )

        return out

    def transpose(self, a):
        """
        Transpose a 2-D array into a contiguous GPU array.
        """

        a = self._validate_array(a)

        if a.ndim != 2:
            raise ValueError(
                "transpose currently supports 2-D arrays only"
            )

        rows, columns = a.shape

        out = cl_array.empty(
            self.queue,
            (columns, rows),
            dtype=np.float32,
        )

        self.transpose_program.transpose_f32(
            self.queue,
            (int(rows), int(columns)),
            None,
            a.data,
            out.data,
            np.uint32(rows),
            np.uint32(columns),
        )

        return out

    def matmul(self, a, b):
        """
        Matrix multiplication.

        Uses PyCLBlast when available. Otherwise it uses
        the fallback OpenCL kernel.
        """

        a = self._validate_array(a, "a")
        b = self._validate_array(b, "b")

        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(
                "matmul requires 2-D arrays"
            )

        if a.shape[1] != b.shape[0]:
            raise ValueError(
                f"Incompatible shapes: "
                f"{a.shape} @ {b.shape}"
            )

        if a.queue.context != b.queue.context:
            raise ValueError(
                "Arrays must use the same OpenCL context."
            )

        m, k = a.shape
        _, n = b.shape

        # Ensure row-major contiguous arrays.
        a = a.copy()
        b = b.copy()

        out = cl_array.empty(
            self.queue,
            (m, n),
            dtype=np.float32,
        )

        if pyclblast is not None:
            pyclblast.gemm(
                self.queue,
                m,
                n,
                k,
                a,
                b,
                out,
                a_ld=k,
                b_ld=n,
                c_ld=n,
            )
        else:
            self.matmul_program.matmul_f32(
                self.queue,
                (int(m), int(n)),
                None,
                a.data,
                b.data,
                out.data,
                np.uint32(m),
                np.uint32(k),
                np.uint32(n),
            )

        return out

    def im2col(self, input_array, kernel_size, stride=1, padding=0):
        """
        Convert an image to column format (im2col) for convolution.

        Parameters
        ----------
        input_array : cl_array.Array
            Input image array of shape (channels, height, width).
        kernel_size : int or tuple
            Size of the convolution kernel. If an int is provided,
            it is assumed to be square.
        stride : int or tuple, optional
            Stride of the convolution. Default is 1.
        padding : int or tuple, optional
            Amount of zero-padding added to the input image. Default is 0.
        """
        input_array = self._validate_array(input_array, "input_array")

        if input_array.ndim != 3:
            raise ValueError(
                "im2col currently supports 3-D arrays only "
                "(channels, height, width)"
            )

        channels, height, width = input_array.shape

        if isinstance(kernel_size, int):
            kernel_height = kernel_width = kernel_size
        else:
            kernel_height, kernel_width = kernel_size

        if isinstance(stride, int):
            stride_height = stride_width = stride
        else:
            stride_height, stride_width = stride

        if isinstance(padding, int):
            pad_height = pad_width = padding
        else:
            pad_height, pad_width = padding

        out_height = (
            (height + 2 * pad_height - kernel_height) // stride_height + 1
        )
        out_width = (
            (width + 2 * pad_width - kernel_width) // stride_width + 1
        )

        out_shape = (
            channels * kernel_height * kernel_width,
            out_height * out_width,
        )

        out = cl_array.empty(
            self.queue,
            out_shape,
            dtype=np.float32,
        )

        self.sliding_program.im2col(
            self.queue,
            self._global_size(out.size),
            None,
            input_array.data,
            np.uint32(channels),
            np.uint32(height),
            np.uint32(width),
            np.uint32(kernel_height),
            np.uint32(kernel_width),
            np.uint32(pad_height),
            np.uint32(pad_width),
            np.uint32(stride_height),
            np.uint32(stride_width),
            np.uint32(out_height),
            np.uint32(out_width),
            out.data,
        )

        return out

    def col2im(self, col_array, input_shape, kernel_size, stride=1, padding=0):
        """
        Convert column format back to image format (col2im) for convolution.

        Parameters
        ----------
        col_array : cl_array.Array
            Input column array of shape (channels * kernel_height * kernel_width, out_height * out_width).
        input_shape : tuple
            Shape of the original input image (channels, height, width).
        kernel_size : int or tuple
            Size of the convolution kernel. If an int is provided,
            it is assumed to be square.
        stride : int or tuple, optional
            Stride of the convolution. Default is 1.
        padding : int or tuple, optional
            Amount of zero-padding added to the input image. Default is 0.
        """

        col_array = self._validate_array(col_array, "col_array")

        if col_array.ndim != 2:
            raise ValueError(
                "col2im currently supports 2-D arrays only "
                "(channels * kernel_height * kernel_width, out_height * out_width)"
            )

        channels, height, width = input_shape

        if isinstance(kernel_size, int):
            kernel_height = kernel_width = kernel_size
        else:
            kernel_height, kernel_width = kernel_size

        if isinstance(stride, int):
            stride_height = stride_width = stride
        else:
            stride_height, stride_width = stride

        if isinstance(padding, int):
            pad_height = pad_width = padding
        else:
            pad_height, pad_width = padding

        out_height = (
            (height + 2 * pad_height - kernel_height) // stride_height + 1
        )
        out_width = (
            (width + 2 * pad_width - kernel_width) // stride_width + 1
        )

        if col_array.shape != (channels * kernel_height * kernel_width, out_height * out_width):
            raise ValueError(
                f"Expected col_array shape {(channels * kernel_height * kernel_width, out_height * out_width)}, "
                f"got {col_array.shape}"
            )

        out_shape = (channels, height, width)

        out = cl_array.empty(
            self.queue,
            out_shape,
            dtype=np.float32,
        )

        self.sliding_program.col2im(
            self.queue,
            self._global_size(out.size),
            None,
            col_array.data,
            np.uint32(channels),
            np.uint32(height),
            np.uint32(width),
            np.uint32(kernel_height),
            np.uint32(kernel_width),
            np.uint32(pad_height),
            np.uint32(pad_width),
            np.uint32(stride_height),
            np.uint32(stride_width),
            np.uint32(out_height),
            np.uint32(out_width),
            out.data,
        )

        return out

class GPUArray:
    """
    GPU-resident float32 array.

    The underlying pyopencl.array.Array is available through
    the .array property.
    """

    def __init__(self, data, backend: OpenCLBackend |  None = None):
        self.backend = (
            backend
            if backend is not None
            else OpenCLBackend.instance()
        )

        if isinstance(data, GPUArray):
            self.array = data.array
            return

        if isinstance(data, cl_array.Array):
            if data.dtype != np.dtype(np.float32):
                raise TypeError(
                    "GPUArray only supports float32"
                )

            self.array = data
            return

        self.array = self.backend.upload(data)

    def _coerce_operand(self, other):
        if isinstance(other, GPUArray):
            return other.array

        if isinstance(other, cl_array.Array):
            return other

        return other

    @classmethod
    def empty(cls, shape, backend=None):
        backend = backend or OpenCLBackend.instance()

        return cls(
            backend.empty(shape),
            backend=backend,
        )

    @classmethod
    def zeros(cls, shape, backend=None):
        backend = backend or OpenCLBackend.instance()

        return cls(
            backend.zeros(shape),
            backend=backend,
        )

    @staticmethod
    def _is_scalar_operand(value):
        return (
                isinstance(value, numbers.Number)
                or isinstance(value, np.generic)
        )

    @classmethod
    def ones(cls, shape, backend=None):
        backend = backend or OpenCLBackend.instance()

        return cls(
            backend.ones(shape),
            backend=backend,
        )

    @property
    def data(self):
        return self.array

    @property
    def shape(self):
        return self.array.shape

    @property
    def ndim(self):
        return self.array.ndim

    @property
    def size(self):
        return self.array.size

    @property
    def dtype(self):
        return self.array.dtype

    @property
    def queue(self):
        return self.array.queue

    @property
    def context(self):
        return self.array.queue.context

    def get(self):
        return self.array.get()

    def wait(self):
        self.queue.finish()
        return self

    def copy(self):
        return GPUArray(
            self.array.copy(),
            backend=self.backend,
        )

    def _coerce(self, other):
        if isinstance(other, GPUArray):
            return other

        if isinstance(other, cl_array.Array):
            return GPUArray(
                other,
                backend=self.backend,
            )

        if np.isscalar(other):
            other = np.full(
                self.shape,
                other,
                dtype=np.float32,
            )

        return GPUArray(
            other,
            backend=self.backend,
        )

    def _binary(self, other, operation):
        other = self._coerce(other)

        if self.context != other.context:
            raise ValueError(
                "GPUArray objects use different contexts"
            )

        result = getattr(self.backend, operation)(
            self.array,
            other.array,
        )

        return GPUArray(
            result,
            backend=self.backend,
        )

    def _scalar_op(self, scalar, operation):
        """Call a backend scalar operation directly with the raw scalar."""
        result = getattr(self.backend, operation)(
            self.array,
            scalar,
        )
        return GPUArray(result, backend=self.backend)

    def __add__(self, other):
        other = self._coerce_operand(other)

        if self._is_scalar_operand(other):
            return self._scalar_op(other, "add_scalar")

        return self._binary(other, "add")

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        other = self._coerce_operand(other)

        if self._is_scalar_operand(other):
            return self._scalar_op(other, "sub_scalar")

        return self._binary(other, "sub")

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        other = self._coerce_operand(other)

        if self._is_scalar_operand(other):
            return self._scalar_op(other, "mul_scalar")

        return self._binary(other, "mul")

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        other = self._coerce_operand(other)

        if self._is_scalar_operand(other):
            return self._scalar_op(other, "div_scalar")

        return self._binary(other, "div")

    def __rtruediv__(self, other):
        return self._coerce(other) / self

    def __neg__(self):
        return GPUArray(
            self.backend.neg(self.array),
            backend=self.backend,
        )

    def __abs__(self):
        return GPUArray(
            self.backend.abs(self.array),
            backend=self.backend,
        )

    def __pow__(self, power):
        if not isinstance(power, numbers.Number):
            raise TypeError(
                f"Power must be a numeric scalar, got {type(power)!r}"
            )

        result = self.backend.power(self.array, np.float32(power))
        return GPUArray(result, backend=self.backend)

    def __matmul__(self, other):
        other = self._coerce(other)

        return GPUArray(
            self.backend.matmul(
                self.array,
                other.array,
            ),
            backend=self.backend,
        )

    def transpose(self):
        return GPUArray(
            self.backend.transpose(self.array),
            backend=self.backend,
        )

    @property
    def T(self):
        return self.transpose()

    def reshape(self, shape):
        return GPUArray(
            self.array.reshape(shape),
            backend=self.backend,
        )

    def log(self):
        return GPUArray(self.backend.log(self.array))

    def sum(self):
        return GPUArray(
            cl_array.sum(self.array),
            backend=self.backend,
        )

    def mean(self):
        return self.sum() / float(self.size)

    def softmax(self):
        return GPUArray(
            self.backend.softmax(self.array),
            backend=self.backend,
        )

    def index_select(self, indices):
        """Select rows by integer indices using the GPU kernel."""
        return GPUArray(
            self.backend.index_select(self.array, indices),
            backend=self.backend,
        )

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            # Single row → use index_select with one-element array
            if self.ndim == 1:
                return self.array.get()[int(key)]
            return self.index_select(np.array([int(key)]))

        if isinstance(key, slice):
            indices = np.arange(*key.indices(self.shape[0]), dtype=np.int32)
            if len(indices) == 0:
                return GPUArray(
                    np.empty((0,) + self.shape[1:], dtype=np.float32),
                    backend=self.backend,
                )
            return self.index_select(indices)

        if isinstance(key, (list, np.ndarray)):
            indices = np.asarray(key, dtype=np.int32)
            return self.index_select(indices)

        raise TypeError(f"Unsupported index type: {type(key)!r}")

    def sigmoid(self):
        return GPUArray(
            self.backend.sigmoid(self.array),
            backend=self.backend,
        )

    def relu(self):
        return GPUArray(
            self.backend.relu(self.array),
            backend=self.backend,
        )

    def im2col(self, kernel_size=3, stride=1, padding=0):
        return GPUArray(
            self.backend.im2col(self.data, kernel_size, stride, padding),
            backend=self.backend,
        )

    def col2im(self, input_shape, kernel_size=3, stride=1, padding=0):
        return GPUArray(
            self.backend.col2im(
                self.data, input_shape, kernel_size, stride, padding
            ),
            backend=self.backend,
        )

    def tolist(self):
        return self.array.get().tolist()

    def __repr__(self):
        return (
            f"GPUArray("
            f"shape={self.shape}, "
            f"dtype={self.dtype}"
            f")"
        )