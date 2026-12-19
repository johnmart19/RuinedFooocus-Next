"""Static OpenVINO denoiser for unmodified, file-backed Anima models."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from ruinedfooocus.core.paths import APP_ROOT, data_path


def _prepare(path, folder, shape):
    import comfy.model_management as mm

    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        command = [
            sys.executable,
            "-m",
            "ruinedfooocus.backends.comfy.openvino_export",
            str(path),
            str(Path(tmp) / "model.xml"),
            *map(str, shape),
        ]
        with (
            tempfile.TemporaryFile() as log,
            subprocess.Popen(
                command,
                cwd=APP_ROOT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                stdout=log,
                stderr=subprocess.STDOUT,
            ) as process,
        ):
            try:
                while process.poll() is None:
                    mm.throw_exception_if_processing_interrupted()
                    time.sleep(0.3)
            finally:
                if process.poll() is None:
                    process.kill()
            if process.returncode:
                log.seek(max(0, log.tell() - 1200))
                raise RuntimeError(f"OpenVINO export failed: {log.read().decode(errors='replace')}")
        # Publish both files together only after a successful trace.
        if not folder.exists():
            Path(tmp).rename(folder)


# Each saved denoiser with its compiled kernels takes about 10 GB of disk; keep the
# most recently used ones (one per checkpoint and size) and delete older ones.
KEEP_SAVED = 2


def _prune(current, keep=KEEP_SAVED):
    import shutil

    os.utime(current)
    saved = sorted(
        (entry for entry in current.parent.iterdir() if entry.is_dir()),
        key=lambda entry: entry.stat().st_mtime,
        reverse=True,
    )
    for entry in saved[keep:]:
        if entry != current and not entry.name.startswith("tmp"):
            shutil.rmtree(entry, ignore_errors=True)


def _compile(path, shape):
    import openvino
    from ruinedfooocus.features.models.model_identity import cached_file_sha256

    core = openvino.Core()
    device = core.get_property("GPU", "FULL_DEVICE_NAME")
    started = time.monotonic()
    digest = cached_file_sha256(path, data_path("cache", "hashes")).lower()
    version = openvino.__version__.split("-")[0]
    key = f"v2-{version}-{digest[:32]}-{'x'.join(map(str, shape))}"
    folder = data_path("cache", "gpu-kernels", "openvino", key)
    if not folder.exists():
        print(f"OpenVINO: preparing {path.name} for {device}, shape {shape}", flush=True)
        _prepare(path, folder, shape)
    _prune(folder)
    core.set_property({"CACHE_DIR": str(folder / "kernels")})
    compiled = core.compile_model(
        str(folder / "model.xml"), "GPU", {"INFERENCE_PRECISION_HINT": "f16"}
    )
    devices = compiled.get_property("EXECUTION_DEVICES")
    print(
        f"OpenVINO: {path.name} ready on {device} {devices} in {time.monotonic() - started:.1f}s",
        flush=True,
    )
    return compiled


class _Denoiser:
    """Keep one resolution alive for the lifetime of ComfyUI's cached loader."""

    def __init__(self, path):
        self.path = path
        self.shape = self.compiled = None

    def __call__(self, executor, x, timesteps, context, fps=None, padding_mask=None, **kwargs):
        import torch
        import comfy.model_management as mm

        options = kwargs.get("transformer_options", {})
        if (
            fps is not None
            or padding_mask is not None
            or options.get("patches")
            or options.get("patches_replace")
            or x.ndim != 5
            or x.shape[1:3] != (16, 1)
        ):
            return executor(x, timesteps, context, fps, padding_mask, **kwargs)
        shape = (*x.shape[-2:], *context.shape[1:])
        if self.shape != shape or self.compiled is None:
            self.compiled = None
            self.compiled = _compile(self.path, shape)
            self.shape = shape
        outputs = []
        started = time.monotonic()
        for i in range(x.shape[0]):
            mm.throw_exception_if_processing_interrupted()
            inputs = [
                (v if v.shape[0] == 1 else v[i : i + 1]).float().cpu().numpy()
                for v in (x, timesteps, context)
            ]
            result = torch.from_numpy(self.compiled(inputs)[0])
            if not torch.isfinite(result).all():
                self.compiled = None
                raise RuntimeError("OpenVINO returned non-finite predictions")
            outputs.append(result)
        print(
            f"OpenVINO: {self.compiled.get_property('EXECUTION_DEVICES')} "
            f"{len(outputs)} predictions in {time.monotonic() - started:.2f}s",
            flush=True,
        )
        return torch.cat(outputs).to(x)


class RFOpenVINOAnima:
    CATEGORY = "RuinedFooocus/image"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"folder": (["checkpoints", "diffusion_models"],), "name": ("STRING",)}}

    def load(self, folder, name):
        import folder_paths
        import torch
        from comfy import model_patcher
        from comfy.patcher_extension import WrappersMP

        path = Path(folder_paths.get_full_path_or_raise(folder, name))
        if path.suffix.lower() != ".safetensors":
            raise ValueError("Expected an Anima safetensors file")
        base = _mapped_model(path, manual_cast=torch.float32)
        cpu = torch.device("cpu")
        patcher = model_patcher.ModelPatcher(base, load_device=cpu, offload_device=cpu)
        patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "rf_anima", _Denoiser(path))
        return (patcher,)


def _mapped_model(path, manual_cast):
    import torch
    from comfy import model_detection, utils

    weights, metadata = utils.load_torch_file(str(path), return_metadata=True)
    prefix = model_detection.unet_prefix_from_state_dict(weights)
    config = model_detection.model_config_from_unet(weights, prefix, metadata=metadata)
    if type(config).__name__ != "Anima":
        raise ValueError("Expected Anima weights")
    if any(t.dtype != torch.bfloat16 for k, t in weights.items() if k.startswith(prefix)):
        raise ValueError("Anima static export requires BF16 weights")
    cpu = torch.device("cpu")
    config.set_inference_dtype(torch.bfloat16, manual_cast, device=cpu)
    base = config.get_model(weights, prefix, device=cpu)
    # Retain the safetensors mapping instead of copying the complete denoiser
    # into private CPU RAM alongside the GPU copy on shared-memory systems.
    base.load_model_weights(weights, prefix, assign=True)
    return base
