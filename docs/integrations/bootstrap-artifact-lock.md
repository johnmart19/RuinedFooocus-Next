# Bootstrap artifact lock

The early startup install uses the repository-owned `requirements_versions.txt`.
It pins pip, wheel, packaging, pygit2, setuptools, torchruntime, cffi and
pycparser, including the older Python 3.10 variants. Both application entry paths
use the same wheel-only installer. It enforces SHA-256 and disables pip configuration and the version check. Online
startup stages the selected locked wheels from the official PyPI index before
installing from the staging directory with index access disabled. A verified
local wheelhouse can also be passed to the same offline installer.

The lock contains 236 wheel SHA-256 values from ten exact PyPI releases. Each
digest and length was compared with the full download from
`files.pythonhosted.org` using the corresponding PyPI version record. Source
archives and yanked artifacts were excluded. A routine update changes the
versions and digests in a reviewed commit after verifying the replacement
publisher bytes and closing the wheel dependency set. Runtime installs read
that committed lock directly.

## Wheel eligibility and runtime coverage

The early wheel lock is independent of the selected image backend. The table
records standard GIL-enabled CPython tags with a matching early wheel set.
Windows x64 / Python 3.12 is the executed offline install. The other rows are
tag checks against the verified wheel set.

| Target                        | Early bootstrap wheel set       | Later runtime admission                                                                              |
| ----------------------------- | ------------------------------- | ---------------------------------------------------------------------------------------------------- |
| Windows x64                   | CPython 3.10–3.14               | CPU, supported CUDA builds, Intel XPU and AMD ROCm are selected through the existing runtime policy. |
| Windows Arm64                 | CPython 3.11–3.14               | Separate wheel and device admission applies. CPython 3.10 lacks both required native early wheels.   |
| Linux x64 and WSL             | CPython 3.10–3.14 on glibc 2.39 | CPU, CUDA, XPU and ROCm use their published wheel/runtime combinations and host capability checks.   |
| Linux Arm64                   | CPython 3.10–3.14 on glibc 2.39 | Uses the existing platform-specific CPU/vendor recipe where matching wheels exist.                   |
| macOS Intel and Apple Silicon | CPython 3.10–3.14 on macOS 15   | The existing platform-specific CPU/MPS recipe still controls image runtime eligibility.              |

## ComfyUI and backend wheel closures

The later package plan currently resolves the pinned ComfyUI base, RF module
overlay, optional API overlay and selected vendor recipe. It validates the
report's URLs and hashes during acquisition, then installs the acquired wheel
set offline. Its current dependency choices and initial digests still come
from remote metadata at startup.

To harden that stage, a reviewed release job can produce one immutable
manifest per supported platform tag, CPython ABI, runtime recipe and API
overlay. Bind each manifest to the pinned ComfyUI requirements, RF overlay
digests and exact backend recipe. Record every wheel's exact version, file
name, publisher URL, byte count, SHA-256, dependency markers and requested
extras. Assign each package to its intended publisher before verification.
Use the vendor's published wheel indexes or checksum manifests to establish
the origin, then independently hash the downloaded bytes and admit only the
reviewed closure. Commit the manifest before making that target eligible for
automatic installation.

The runtime can then select that manifest before resolving dependencies,
reuse the existing wheel-only download and offline install steps, and
reject any incomplete or incompatible manifest before modifying a Python
environment. Preserved installations need a matching reviewed closure or can
continue under the existing no-install launch option. Nightly releases,
vendor extras, API overlays and additional platform tags need their own
reviewed manifests and disposable offline install receipts. This commit
does not change the later stage's resolver or its platform behavior.
