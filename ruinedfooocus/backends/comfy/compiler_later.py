"""PyTorch's compiler (``torch._dynamo``) is loaded when something compiles, not at the start.

comfy-kitchen imports it without using it, torchvision takes one check from it, and ComfyUI
marks two functions with it. That took 1.2-1.9 s of every start; RF compiles no model there.
"""

from contextlib import contextmanager
import importlib
import sys
from types import ModuleType

NAME = "torch._dynamo"


def _real(name=NAME):
    """The compiler itself, in place of the stand-ins."""
    _remove()
    return importlib.import_module(name)


def _remove():
    for name in (NAME, f"{NAME}.utils"):
        if isinstance(sys.modules.get(name), _StandIn):
            del sys.modules[name]
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(vars(torch).get("_dynamo"), _StandIn):
        del torch._dynamo


class _StandIn(ModuleType):
    def __getattr__(self, name):
        # Import looks for these on every module; asking is not using. Only another
        # submodule of the compiler needs the package's __path__, and so the package.
        if name.startswith("__") and (name, self.__name__) != ("__path__", NAME):
            raise AttributeError(name)
        return getattr(_real(self.__name__), name)


def _disable(function=None, *_args, **_options):
    """``torch._dynamo.disable``: the mark the compiler looks for on a function."""
    if function is None:
        return _disable
    function._torchdynamo_disable = True
    return function


def _is_compile_supported(device_type):
    return _real(f"{NAME}.utils").is_compile_supported(device_type)


@contextmanager
def compiler_later():
    """While ComfyUI loads, answer the few uses of the compiler without loading it."""
    if NAME in sys.modules:
        yield
        return
    package, utils = _StandIn(NAME), _StandIn(f"{NAME}.utils")
    package.disable = _disable
    package.utils = utils
    utils.is_compile_supported = _is_compile_supported
    sys.modules[NAME], sys.modules[f"{NAME}.utils"] = package, utils
    try:
        yield
    finally:
        _remove()
