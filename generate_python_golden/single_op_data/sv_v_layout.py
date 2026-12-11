"""Native local-SV V storage, keeping each 32-channel KV head contiguous."""
import numpy as np

V_NATIVE_REMAP = [0, 5, 6, 1, 2, 3, 4] + list(range(7, 26))
V_NATIVE_LAYOUT = 'SA_N8_K2_N4_per_head32'


def native_v_d(matrix):
    matrix = np.asarray(matrix)
    assert matrix.ndim == 2 and matrix.shape[1] == 32
    assert matrix.shape[0] % 32 == 0
    return np.concatenate([
        matrix[start:start+32].reshape(4, 8, 16, 2).transpose(2, 0, 3, 1).reshape(-1)
        for start in range(0, matrix.shape[0], 32)])


def inverse_native_v(raw, channels):
    assert channels % 32 == 0
    return np.concatenate([
        raw[start*32:(start+32)*32].reshape(16, 4, 2, 8).transpose(1, 3, 0, 2).reshape(32, 32)
        for start in range(0, channels, 32)])
