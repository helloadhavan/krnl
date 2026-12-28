from __future__ import annotations

import numpy as np


def _as_pair(value, name, minimum):
    """Normalize an int or 2-tuple into an ``(height, width)`` pair."""
    if isinstance(value, (int, np.integer)):
        pair = (int(value), int(value))
    else:
        try:
            first, second = value
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"{name} must be an int or a 2-tuple of ints, got {value!r}"
            ) from exc
        pair = (int(first), int(second))

    if any(component < minimum for component in pair):
        raise ValueError(
            f"{name} must be >= {minimum}, got {pair}"
        )

    return pair


class CPUBackend:
    """
    NumPy backend implementing array operations on the CPU.

    Mirrors the array-based API of :class:`OpenCLBackend` for the
    operations that are available on both devices.
    """

    _instance = None

    @classmethod
    def instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @staticmethod
    def _validate_array(value, name="value"):
        if not isinstance(value, np.ndarray):
            raise TypeError(
                f"{name} must be a numpy.ndarray got {type(value)}"
            )

        if value.dtype != np.dtype(np.float32):
            raise TypeError(
                f"{name} must have dtype float32"
            )

        return np.ascontiguousarray(value)

    @staticmethod
    def _input_shape(input_shape):
        try:
            channels, height, width = input_shape
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "input_shape must be a 3-tuple (channels, height, width)"
            ) from exc

        channels, height, width = int(channels), int(height), int(width)

        if channels <= 0 or height <= 0 or width <= 0:
            raise ValueError(
                f"input_shape must contain positive sizes, got "
                f"{(channels, height, width)}"
            )

        return channels, height, width

    @staticmethod
    def _output_size(
        height,
        width,
        kernel_height,
        kernel_width,
        stride_height,
        stride_width,
        pad_height,
        pad_width,
    ):
        out_height = (
            (height + 2 * pad_height - kernel_height) // stride_height + 1
        )
        out_width = (
            (width + 2 * pad_width - kernel_width) // stride_width + 1
        )

        if out_height <= 0 or out_width <= 0:
            raise ValueError(
                f"kernel size {(kernel_height, kernel_width)} with "
                f"padding {(pad_height, pad_width)} produces invalid "
                f"output size {(out_height, out_width)}"
            )

        return out_height, out_width

    def im2col(self, input_array, kernel_size, stride=1, padding=0):
        """
        Convert an image to column format (im2col) for convolution.

        Parameters
        ----------
        input_array : numpy.ndarray
            Input image array of shape (channels, height, width) with
            dtype float32.
        kernel_size : int or tuple
            Size of the convolution kernel. If an int is provided,
            it is assumed to be square.
        stride : int or tuple, optional
            Stride of the convolution. Default is 1.
        padding : int or tuple, optional
            Amount of zero-padding added to the input image. Default is 0.

        Returns
        -------
        numpy.ndarray
            Column array of shape
            (channels * kernel_height * kernel_width,
             out_height * out_width).
        """
        input_array = self._validate_array(input_array, "input_array")

        if input_array.ndim != 3:
            raise ValueError(
                "im2col currently supports 3-D arrays only "
                "(channels, height, width)"
            )

        channels, height, width = input_array.shape

        kernel_height, kernel_width = _as_pair(
            kernel_size, "kernel_size", minimum=1
        )
        stride_height, stride_width = _as_pair(
            stride, "stride", minimum=1
        )
        pad_height, pad_width = _as_pair(
            padding, "padding", minimum=0
        )

        out_height, out_width = self._output_size(
            height,
            width,
            kernel_height,
            kernel_width,
            stride_height,
            stride_width,
            pad_height,
            pad_width,
        )

        padded = np.pad(
            input_array,
            ((0, 0), (pad_height, pad_height), (pad_width, pad_width)),
            mode="constant",
        )

        windows = np.lib.stride_tricks.sliding_window_view(
            padded,
            (kernel_height, kernel_width),
            axis=(1, 2),
        )
        windows = windows[
            :, ::stride_height, ::stride_width, :, :
        ][:, :out_height, :out_width, :, :]

        col = windows.transpose(0, 3, 4, 1, 2).reshape(
            channels * kernel_height * kernel_width,
            out_height * out_width,
        )

        return np.ascontiguousarray(col, dtype=np.float32)

    def col2im(self, col_array, input_shape, kernel_size, stride=1, padding=0):
        """
        Convert column format back to image format (col2im) for convolution.

        Parameters
        ----------
        col_array : numpy.ndarray
            Input column array of shape
            (channels * kernel_height * kernel_width,
             out_height * out_width) with dtype float32.
        input_shape : tuple
            Shape of the original input image (channels, height, width).
        kernel_size : int or tuple
            Size of the convolution kernel. If an int is provided,
            it is assumed to be square.
        stride : int or tuple, optional
            Stride of the convolution. Default is 1.
        padding : int or tuple, optional
            Amount of zero-padding added to the input image. Default is 0.

        Returns
        -------
        numpy.ndarray
            Image array of shape (channels, height, width).
        """
        col_array = self._validate_array(col_array, "col_array")

        if col_array.ndim != 2:
            raise ValueError(
                "col2im currently supports 2-D arrays only "
                "(channels * kernel_height * kernel_width, "
                "out_height * out_width)"
            )

        channels, height, width = self._input_shape(input_shape)

        kernel_height, kernel_width = _as_pair(
            kernel_size, "kernel_size", minimum=1
        )
        stride_height, stride_width = _as_pair(
            stride, "stride", minimum=1
        )
        pad_height, pad_width = _as_pair(
            padding, "padding", minimum=0
        )

        out_height, out_width = self._output_size(
            height,
            width,
            kernel_height,
            kernel_width,
            stride_height,
            stride_width,
            pad_height,
            pad_width,
        )

        expected_shape = (
            channels * kernel_height * kernel_width,
            out_height * out_width,
        )
        if col_array.shape != expected_shape:
            raise ValueError(
                f"Expected col_array shape {expected_shape}, "
                f"got {col_array.shape}"
            )

        col = col_array.reshape(
            channels,
            kernel_height,
            kernel_width,
            out_height,
            out_width,
        )

        img = np.zeros(
            (
                channels,
                height + 2 * pad_height,
                width + 2 * pad_width,
            ),
            dtype=np.float32,
        )

        for y in range(kernel_height):
            y_max = y + stride_height * out_height
            for x in range(kernel_width):
                x_max = x + stride_width * out_width
                img[
                    :, y:y_max:stride_height, x:x_max:stride_width
                ] += col[:, y, x, :, :]

        return np.ascontiguousarray(
            img[
                :,
                pad_height:pad_height + height,
                pad_width:pad_width + width,
            ]
        )


__all__ = ["CPUBackend"]
