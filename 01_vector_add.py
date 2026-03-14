"""
Triton Tutorial 01: Vector Addition
Source: https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html
"""
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(
    x_ptr,   # pointer to first input vector
    y_ptr,   # pointer to second input vector
    out_ptr, # pointer to output vector
    n_elements,
    BLOCK_SIZE: tl.constexpr,  # number of elements each program should process
):
    # Each program handles a contiguous chunk of BLOCK_SIZE elements.
    pid = tl.program_id(axis=0)  # 1D launch grid
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # Guard against out-of-bounds memory access when n_elements % BLOCK_SIZE != 0
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    assert x.is_cuda and y.is_cuda
    n_elements = out.numel()

    # Each program covers BLOCK_SIZE elements; we need ceil(n/BLOCK_SIZE) programs.
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=1024)
    return out


# ── correctness check ──────────────────────────────────────────────────────────
torch.manual_seed(0)
size = 2**20  # 1M elements
x = torch.rand(size, device="cuda")
y = torch.rand(size, device="cuda")

out_triton = add(x, y)
out_torch  = x + y

max_diff = torch.max(torch.abs(out_triton - out_torch)).item()
print(f"Max difference (Triton vs PyTorch): {max_diff:.2e}")
assert torch.allclose(out_triton, out_torch), "Results don't match!"
print("Correctness check passed.")

# ── benchmark ─────────────────────────────────────────────────────────────────
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=[2**i for i in range(12, 28, 1)],
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "torch"],
        line_names=["Triton", "PyTorch"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="vector-add-performance",
        args={},
    )
)
def benchmark(size, provider):
    x = torch.rand(size, device="cuda", dtype=torch.float32)
    y = torch.rand(size, device="cuda", dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == "torch":
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: x + y, quantiles=quantiles)
    elif provider == "triton":
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: add(x, y), quantiles=quantiles)
    # Bandwidth: read x, read y, write out — 3 tensors of float32
    gbps = lambda ms: 3 * x.numel() * x.element_size() / ms * 1e-6
    return gbps(ms), gbps(max_ms), gbps(min_ms)


benchmark.run(print_data=True, show_plots=False)
