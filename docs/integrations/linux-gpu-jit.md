# Linux GPU JIT prerequisites

The pinned Linux PyTorch/Triton stack compiles small host-side extensions when
some native GPU operations are first used. This applies to ROCm and CUDA; a
successful basic Torch matrix operation does not exercise every JIT path.

After package installation, `app/bootstrap.py` calls
`packaging/linux_gpu_prerequisites.py`. When Triton is installed for a GPU route,
it checks for GCC/Clang and the selected interpreter's `Python.h`. Missing
prerequisites on apt-based distributions are acquired with administrator access:
`gcc`, `libc6-dev`, and `python<major>.<minor>-dev` as needed. An explicit `CC`
is respected; a missing custom compiler requires correction instead of replacement.
Other package managers receive an actionable error. A custom Python may require
its own matching headers even after distro packages are installed.

Windows, CPU routes and offline/install-skip launches do not acquire this
toolchain. No model, compiler benchmark or GPU probe is run by the check.

`python tools/check_cpu.py test_linux_gpu_prerequisites.py test_startup_options.py`
checks installer behavior with mocked commands. Without a C compiler, Triton's
`hip_utils` build fails on first use; on Debian 13 (Python 3.13) the regular launcher
acquires the prerequisites and a Janima prompt then completes on ROCm in about
33 seconds at 1024 × 1024. This does not certify other
GPUs, operating systems or every Triton kernel.
