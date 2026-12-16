"""Generate PTX from the local TileLang GEMM with no PTXAS overrides."""

from unittest.mock import patch
from assemble import DIR, BASE, VERSION
from measure import gpu_status
from tilelang.contrib import nvcc
from tilelang.cuda.compile_options import ptxas
from examples.gemm.example_gemm import matmul

if __name__ == "__main__":
    print(gpu_status())
    assert nvcc.get_nvcc_version() == VERSION
    with patch.dict(ptxas.PTXAS_VALUES, BASE):
        k = matmul.compile(M=1024, N=1024, K=1024, block_M=128, block_N=128, block_K=32)
    src = k.get_kernel_source()
    with (DIR / "gemm.cu").open("x") as out:
        out.write(src)
    with (DIR / "gemm.ptx").open("xb") as out:
        out.write(nvcc.compile_cuda(src, "ptx", "sm_89", options=nvcc.default_compile_options([])))
