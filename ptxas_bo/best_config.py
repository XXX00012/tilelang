"""Per-kernel settings for example_gemm.py on SM 89 using CUDA 13.0.88."""

PTXAS_VALUES = {
    "register-usage-level": 6,
    "allow-expensive-optimizations": None,
    "def-load-cache": 'cg',
    "def-store-cache": None,
    "force-load-cache": None,
    "force-store-cache": 'cs',
    "opt-level": None,
    "maxrregcount": 231,
    "regAllocOptLevel": 2,
    "minnctapersm": None,
    "fmad": False,
    "disable-optimizer-constants": True,
    "optimize-float-atomics": True,
    "dont-merge-basicblocks": False,
    "return-at-end": False,
    "Ofast-compile": 'mid',
    "split-compile": 1,
}

# Verified identical .text.matmul_kernel for this GEMM.
SIMPLIFIED = {
    "register-usage-level": None,
    "allow-expensive-optimizations": None,
    "def-load-cache": None,
    "def-store-cache": None,
    "force-load-cache": None,
    "force-store-cache": 'cs',
    "opt-level": None,
    "maxrregcount": 231,
    "regAllocOptLevel": None,
    "minnctapersm": None,
    "fmad": None,
    "disable-optimizer-constants": None,
    "optimize-float-atomics": None,
    "dont-merge-basicblocks": None,
    "return-at-end": None,
    "Ofast-compile": 'mid',
    "split-compile": None,
}

# Candidate with the lowest initial five-launch mean, before paired retesting.
RAW_MINIMUM = {
    "register-usage-level": None,
    "allow-expensive-optimizations": None,
    "def-load-cache": None,
    "def-store-cache": 'cg',
    "force-load-cache": None,
    "force-store-cache": None,
    "opt-level": None,
    "maxrregcount": 202,
    "regAllocOptLevel": None,
    "minnctapersm": None,
    "fmad": False,
    "disable-optimizer-constants": True,
    "optimize-float-atomics": True,
    "dont-merge-basicblocks": False,
    "return-at-end": True,
    "Ofast-compile": 'min',
    "split-compile": 4,
}
