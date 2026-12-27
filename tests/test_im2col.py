from krnl.backends.GPU_processer import OpenCLBackend
import numpy as np

def im2col_numpy(input_data, filter_h, filter_w, stride=1, pad=0):
    C, H, W = input_data.shape
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1

    img = np.pad(input_data, [(0, 0), (pad, pad), (pad, pad)], 'constant')
    col = np.zeros(
        (C, filter_h, filter_w, out_h, out_w),
        dtype=input_data.dtype,
    )

    for y in range(filter_h):
        y_max = y + stride * out_h
        for x in range(filter_w):
            x_max = x + stride * out_w
            col[:, y, x, :, :] = img[:, y:y_max:stride, x:x_max:stride]

    return col.reshape(C * filter_h * filter_w, out_h * out_w)

def test_im2col():
    backend = OpenCLBackend()

    input_data = np.random.rand(3, 5, 5).astype(np.float32)  # (C, H, W)
    filter_h, filter_w = 3, 3
    stride, pad = 1, 1

    expected_output = im2col_numpy(
        input_data, filter_h, filter_w, stride=stride, pad=pad
    )
    input_gpu = backend.upload(input_data)
    output_gpu = backend.im2col(
        input_gpu, (filter_h, filter_w), stride=stride, padding=pad
    )
    output_gpu_np = output_gpu.get()
    output_col2im = backend.col2im(
        output_gpu, input_data.shape, (filter_h, filter_w), stride=stride, padding=pad
    )
    output_col2im_np = output_col2im.get()
    print("Expected Output:\n", expected_output)
    print("GPU Output:\n", output_gpu_np)
    assert np.allclose(expected_output, output_gpu_np), "im2col results do not match!"
    assert np.allclose(input_data, output_col2im_np), "col2im results do not match!"

if __name__ == "__main__":
    test_im2col()