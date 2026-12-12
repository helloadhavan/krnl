__kernel void add_f32(
    __global const float *a,
    __global const float *b,
    __global float *out,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

__kernel void sub_f32(
    __global const float *a,
    __global const float *b,
    __global float *out,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = a[i] - b[i];
    }
}


__kernel void mul_f32(
    __global const float *a,
    __global const float *b,
    __global float *out,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = a[i] * b[i];
    }
}


__kernel void div_f32(
    __global const float *a,
    __global const float *b,
    __global float *out,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = a[i] / b[i];
    }
}


/*
 * Broadcasting element-wise kernels.
 *
 * Each thread resolves the multi-dimensional index of its output element
 * and accumulates an offset into ``a`` and ``b`` using per-dimension
 * strides. A stride of 0 means the operand is broadcast along that
 * dimension (e.g. a bias vector added to every row).
 */

#define KRNL_BCAST_BODY(EXPR)                          \
    const uint i = get_global_id(0);                   \
                                                       \
    if (i >= n) {                                      \
        return;                                        \
    }                                                  \
                                                       \
    uint rem = i;                                      \
    uint a_off = 0;                                    \
    uint b_off = 0;                                    \
                                                       \
    for (int d = (int)ndim - 1; d >= 0; --d) {         \
        const uint dim = out_shape[d];                 \
        const uint coord = rem % dim;                  \
        rem /= dim;                                    \
        a_off += coord * a_strides[d];                 \
        b_off += coord * b_strides[d];                 \
    }                                                  \
                                                       \
    out[i] = EXPR;

__kernel void add_bcast_f32(
    __global const float *a,
    __global const float *b,
    __global float *out,
    const uint n,
    const uint ndim,
    __global const uint *out_shape,
    __global const uint *a_strides,
    __global const uint *b_strides
)
{
    KRNL_BCAST_BODY(a[a_off] + b[b_off])
}

__kernel void sub_bcast_f32(
    __global const float *a,
    __global const float *b,
    __global float *out,
    const uint n,
    const uint ndim,
    __global const uint *out_shape,
    __global const uint *a_strides,
    __global const uint *b_strides
)
{
    KRNL_BCAST_BODY(a[a_off] - b[b_off])
}

__kernel void mul_bcast_f32(
    __global const float *a,
    __global const float *b,
    __global float *out,
    const uint n,
    const uint ndim,
    __global const uint *out_shape,
    __global const uint *a_strides,
    __global const uint *b_strides
)
{
    KRNL_BCAST_BODY(a[a_off] * b[b_off])
}

__kernel void div_bcast_f32(
    __global const float *a,
    __global const float *b,
    __global float *out,
    const uint n,
    const uint ndim,
    __global const uint *out_shape,
    __global const uint *a_strides,
    __global const uint *b_strides
)
{
    KRNL_BCAST_BODY(a[a_off] / b[b_off])
}


__kernel void neg_f32(
    __global const float *a,
    __global float *out,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = -a[i];
    }
}

__kernel void abs_f32(
    __global const float *a,
    __global float *out,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = fabs(a[i]);
    }
}


__kernel void pow_f32(
    __global const float *a,
    __global float *out,
    const float exponent,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = pow(a[i], exponent);
    }
}

__kernel void log_f32(
    __global const float *a,
    __global float *out,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = log(a[i]);
    }
}


__kernel void relu_f32(
    __global const float *a,
    __global float *out,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = a[i] > 0.0f ? a[i] : 0.0f;
    }
}

__kernel void mul_scalar_f32(
    __global const float *a,
    const float scalar,
    __global float *out,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = a[i] * scalar;
    }
}

__kernel void relu_backward_f32(
    __global const float *input,
    __global const float *gradient,
    __global float *out,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = input[i] > 0.0f ? gradient[i] : 0.0f;
    }
}


__kernel void sigmoid_f32(
    __global const float *input,
    __global float *out,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = 1.0f / (1.0f + exp(-input[i]));
    }
}


__kernel void sigmoid_backward_f32(
    __global const float *output,
    __global const float *gradient,
    __global float *out,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        const float y = output[i];
        out[i] = gradient[i] * y * (1.0f - y);
    }
}


__kernel void fill_f32(
    __global float *out,
    const float value,
    const uint n
)
{
    const uint i = get_global_id(0);

    if (i < n) {
        out[i] = value;
    }
}


__kernel void add_row_bias_f32(
    __global const float *input,
    __global const float *bias,
    __global float *out,
    const uint rows,
    const uint columns
)
{
    const uint i = get_global_id(0);
    const uint total = rows * columns;

    if (i < total) {
        const uint column = i % columns;
        out[i] = input[i] + bias[column];
    }
}


__kernel void sum_to_row_f32(
    __global const float *input,
    __global float *out,
    const uint rows,
    const uint columns
)
{
    const uint column = get_global_id(0);

    if (column < columns) {
        float value = 0.0f;

        for (uint row = 0; row < rows; ++row) {
            value += input[row * columns + column];
        }

        out[column] = value;
    }
}