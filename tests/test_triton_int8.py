"""Test Triton vs cuBLAS int8 matmul performance."""
import torch
import triton
import triton.language as tl
import time


@triton.jit
def int8_dot_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0)
        acc += tl.dot(a, b, allow_tf32=False)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
        offs_k += BLOCK_K

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def triton_int8_matmul(a, b):
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    c = torch.empty((M, N), dtype=torch.int32, device=a.device)
    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_M']), triton.cdiv(N, meta['BLOCK_N']))
    int8_dot_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=32, BLOCK_N=32, BLOCK_K=32,
    )
    return c


if __name__ == "__main__":
    print('=== Triton vs cuBLAS int8 ===\n')

    for n in [64, 256, 512, 1024, 2048, 4096]:
        K = 96
        a = torch.randint(-128, 127, (n, K), dtype=torch.int8, device='cuda')
        b = torch.randint(-128, 127, (K, n), dtype=torch.int8, device='cuda')

        # Warmup
        for _ in range(10):
            _ = triton_int8_matmul(a, b)
            _ = torch._int_mm(a, b)
        torch.cuda.synchronize()

        # Triton
        trials = 100
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(trials):
            _ = triton_int8_matmul(a, b)
        torch.cuda.synchronize()
        triton_time = (time.perf_counter() - start) / trials * 1000

        # cuBLAS
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(trials):
            _ = torch._int_mm(a, b)
        torch.cuda.synchronize()
        cublas_time = (time.perf_counter() - start) / trials * 1000

        winner = "Triton" if triton_time < cublas_time else "cuBLAS"
        ratio = min(triton_time, cublas_time) / max(triton_time, cublas_time)
        print(f'n={n:4d}: Triton={triton_time:.4f}ms, cuBLAS={cublas_time:.4f}ms, winner={winner} ({ratio:.2f}x)')
