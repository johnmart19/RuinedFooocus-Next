"""Static OpenVINO denoiser for file-backed Anima models, with LoRAs merged in."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from ruinedfooocus.core.paths import APP_ROOT, data_path


def _prepare(folder, arguments):
    """Run the export helper with ``arguments`` ({xml} is the model path) into ``folder``."""
    import comfy.model_management as mm

    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        xml = str(Path(tmp) / "model.xml")
        command = [
            sys.executable,
            "-m",
            "ruinedfooocus.backends.comfy.openvino_export",
            *(xml if argument == "{xml}" else str(argument) for argument in arguments),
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


def _compile(path, shape, loras=()):
    import hashlib

    import openvino
    from ruinedfooocus.features.models.model_identity import cached_file_sha256

    core = openvino.Core()
    device = core.get_property("GPU", "FULL_DEVICE_NAME")
    started = time.monotonic()
    hashes = data_path("cache", "hashes")
    digest = cached_file_sha256(path, hashes).lower()
    version = openvino.__version__.split("-")[0]
    key = f"v2-{version}-{digest[:32]}-{'x'.join(map(str, shape))}"
    if loras:
        merged = ";".join(
            f"{cached_file_sha256(lora, hashes).lower()}@{strength:g}" for lora, strength in loras
        )
        key += f"-lora{hashlib.sha256(merged.encode()).hexdigest()[:12]}"
    folder = data_path("cache", "gpu-kernels", "openvino", key)
    if not folder.exists():
        import json

        names = " + ".join([path.name, *(Path(lora).name for lora, _ in loras)])
        print(f"OpenVINO: preparing {names} for {device}, shape {shape}", flush=True)
        merged_loras = json.dumps([[str(lora), strength] for lora, strength in loras])
        _prepare(folder, [path, "{xml}", *shape, merged_loras])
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

    def __init__(self, path, loras=()):
        self.path = path
        self.loras = tuple(loras)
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
            if self.loras:
                # RF's own copy has no LoRA applied: the runner redoes the job on
                # CPU from the original graph instead of returning unmerged results.
                raise RuntimeError("This Anima call needs PyTorch with its LoRAs; using CPU")
            return executor(x, timesteps, context, fps, padding_mask, **kwargs)
        shape = (*x.shape[-2:], *context.shape[1:])
        if self.shape != shape or self.compiled is None:
            self.compiled = None
            self.compiled = _compile(self.path, shape, self.loras)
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
        return {
            "required": {"folder": (["checkpoints", "diffusion_models"],), "name": ("STRING",)},
            # JSON [[lora file name, strength], ...] merged into the saved denoiser.
            "optional": {"loras": ("STRING", {"default": ""})},
        }

    def load(self, folder, name, loras=""):
        import json

        import folder_paths
        import torch
        from comfy import model_patcher
        from comfy.patcher_extension import WrappersMP

        path = Path(folder_paths.get_full_path_or_raise(folder, name))
        if path.suffix.lower() != ".safetensors":
            raise ValueError("Expected an Anima safetensors file")
        merged = [
            (Path(folder_paths.get_full_path_or_raise("loras", lora)), float(strength))
            for lora, strength in (json.loads(loras) if loras else [])
        ]
        base = _mapped_model(path, manual_cast=torch.float32)
        cpu = torch.device("cpu")
        patcher = model_patcher.ModelPatcher(base, load_device=cpu, offload_device=cpu)
        patcher.add_wrapper_with_key(
            WrappersMP.DIFFUSION_MODEL, "rf_anima", _Denoiser(path, merged)
        )
        return (patcher,)


_vae_failed = set()


def _compile_vae(path, shape):
    """Anima's VAE decoder on the GPU for latents of ``shape`` (height, width)."""
    import openvino
    from ruinedfooocus.features.models.model_identity import cached_file_sha256

    core = openvino.Core()
    started = time.monotonic()
    digest = cached_file_sha256(path, data_path("cache", "hashes")).lower()
    version = openvino.__version__.split("-")[0]
    key = f"vae1-{version}-{digest[:32]}-{'x'.join(map(str, shape))}"
    folder = data_path("cache", "gpu-kernels", "openvino-vae", key)
    if not folder.exists():
        print(f"OpenVINO: preparing VAE decoder {path.name}, latent {shape}", flush=True)
        _prepare(folder, ["vae", path, "{xml}", *shape])
    _prune(folder)
    core.set_property({"CACHE_DIR": str(folder / "kernels")})
    # FP16 decodes this VAE badly (72 % error on Iris Xe); FP32 matches PyTorch and is
    # still about 4x faster than the CPU.
    compiled = core.compile_model(
        str(folder / "model.xml"), "GPU", {"INFERENCE_PRECISION_HINT": "f32"}
    )
    print(f"OpenVINO: VAE decoder ready in {time.monotonic() - started:.1f}s", flush=True)
    return compiled


class RFOpenVINOVAEDecode:
    """VAEDecode whose Wan-family decoder runs on the GPU; anything else decodes as usual."""

    CATEGORY = "RuinedFooocus/image"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    compiled = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",), "vae_name": ("STRING",)}}

    def decode(self, samples, vae, vae_name):
        import folder_paths
        import torch

        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        model = vae.first_stage_model
        path = folder_paths.get_full_path("vae", vae_name)
        shape = tuple(latent.shape[-2:])
        key = (path, shape)
        if (
            path is None
            or type(model).__name__ != "WanVAE"
            or latent.ndim != 5
            or latent.shape[1:3] != (16, 1)
            or key in _vae_failed
        ):
            return (self._decoded(vae, latent),)
        try:
            if key not in self.compiled:
                self.compiled.clear()
                self.compiled[key] = _compile_vae(Path(path), shape)
        except Exception as error:  # noqa: BLE001 - decode on CPU instead
            _vae_failed.add(key)
            print(f"OpenVINO: VAE decoder unavailable ({error}); decoding on CPU.", flush=True)
            return (self._decoded(vae, latent),)
        compiled, original = self.compiled[key], model.decode

        def gpu_decode(z, output_buffer=None, **options):
            if tuple(z.shape[1:]) != (16, 1, *shape):
                return original(z, output_buffer=output_buffer, **options)
            started = time.monotonic()
            out = torch.cat(
                [
                    torch.from_numpy(compiled([z[i : i + 1].float().cpu().numpy()])[0])
                    for i in range(z.shape[0])
                ]
            )
            print(f"OpenVINO: VAE decode in {time.monotonic() - started:.2f}s", flush=True)
            if output_buffer is not None:
                output_buffer.copy_(out.to(output_buffer))
                return output_buffer
            return out.to(z.dtype)

        model.decode = gpu_decode
        try:
            return (self._decoded(vae, latent),)
        finally:
            del model.decode  # back to the class method

    @staticmethod
    def _decoded(vae, latent):
        images = vae.decode(latent)
        # As ComfyUI's VAEDecode: video-shaped output folds its frames into the batch.
        if images.ndim == 5:
            images = images.reshape(-1, *images.shape[-3:])
        return images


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
