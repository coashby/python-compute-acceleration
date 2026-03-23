#include <metal_stdlib>
using namespace metal;

/*
Multiply the contents of the input array x_in by the scalar value a and store
the result in the output array y_out.

:param x_in float*:
    An input array of floats.
:param a float*:
    A scalar value.
:param y_out float*:
    An output array that stores the product of x_in and a
*/
kernel void scalar_multiply(
    device float* x_in [[buffer(0)]],
    device float* a [[buffer(1)]],
    device float* y_out [[buffer(2)]],
    uint g_id [[thread_position_in_grid]]) {
    y_out[g_id] = x_in[g_id] * a[0];
}
