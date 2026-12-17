__kernel void im2col(
    __global const float* data_im,
    const int channels, const int height, const int width,
    const int ksize_h, const int ksize_w,
    const int pad_h, const int pad_w,
    const int stride_h, const int stride_w,
    const int height_col, const int width_col,
    __global float* data_col)
{
    int index = get_global_id(0);
    int total_threads = channels * height_col * width_col;
    if (index >= total_threads) return;

    int w_col = index % width_col;
    int h_col = (index / width_col) % height_col;
    int c_im = index / (width_col * height_col);
    int c_col = c_im * ksize_h * ksize_w;

    int h_offset = h_col * stride_h - pad_h;
    int w_offset = w_col * stride_w - pad_w;

    __global float* data_col_ptr = data_col + (c_col * height_col + h_col) * width_col + w_col;
    __global const float* data_im_ptr = data_im + (c_im * height + h_offset) * width + w_offset;

    for (int i = 0; i < ksize_h; ++i) {
        for (int j = 0; j < ksize_w; ++j) {
            int h_im = h_offset + i;
            int w_im = w_offset + j;
            *data_col_ptr = (h_im >= 0 && w_im >= 0 && h_im < height && w_im < width)
                            ? data_im_ptr[i * width + j] : 0.0f;
            data_col_ptr += height_col * width_col;
        }
    }
}

__kernel void col2im(
    __global const float* data_col,
    const int channels, const int height, const int width,
    const int ksize_h, const int ksize_w,
    const int pad_h, const int pad_w,
    const int stride_h, const int stride_w,
    const int height_col, const int width_col,
    __global float* data_im)
{
    int index = get_global_id(0);
    int total_threads = channels * height * width;
    if (index >= total_threads) return;

    float val = 0.0f;
    int w = index % width + pad_w;
    int h = (index / width) % height + pad_h;
    int c = index / (width * height);

    int w_col_start = (w < ksize_w) ? 0 : (w - ksize_w) / stride_w + 1;
    int w_col_end = min(w / stride_w + 1, width_col);
    int h_col_start = (h < ksize_h) ? 0 : (h - ksize_h) / stride_h + 1;
    int h_col_end = min(h / stride_h + 1, height_col);

    for (int h_col = h_col_start; h_col < h_col_end; ++h_col) {
        for (int w_col = w_col_start; w_col < w_col_end; ++w_col) {
            int h_k = h - h_col * stride_h;
            int w_k = w - w_col * stride_w;
            int data_col_index = (((c * ksize_h + h_k) * ksize_w + w_k) * height_col + h_col) * width_col + w_col;
            val += data_col[data_col_index];
        }
    }
    data_im[index] = val;
}