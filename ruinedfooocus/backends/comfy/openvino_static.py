"""Saved static OpenVINO denoisers and VAE decoders for file-backed image models.

A supported diffusion model (Anima, SDXL, PixelDiT) loaded straight from a BF16 or FP16
safetensors file, with model-only LoRAs of fixed strength, is traced once per
weights, LoRAs and input shapes in a helper process and saved under
``cache/gpu-kernels/openvino``; OpenVINO's kernel cache makes later loads fast.
RF itself maps the weights from the file instead of keeping a private copy. Each
image of a batch runs on its own, so a batch-size change never compiles again.

Not supported: SD 3.5 (ComfyUI's MMDiT has no DIFFUSION_MODEL wrapper, so a
saved model would never be called) and Lumina 2 (its prompt length varies, so
each prompt would need its own export, and its 8 GB text encoder plus the export
does not fit in 20 GB of RAM).
"""

import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import weakref

from ruinedfooocus.core.paths import APP_ROOT, data_path

# ComfyUI model classes with a static export, and the GPU precision each runs in.
FAMILIES = {
    "Anima": "f16",  # with its residual stream rescaled into FP16 range at export
    "SDXL": "f16",
    "PixelDiTT2I": "f32",  # FP16 predictions overflow (non-finite on Iris Xe)
}
# Free RAM preparing a denoiser needs, per byte of its weights: the helper maps the
# weights and holds OpenVINO's copy while tracing.
PREPARE_RAM_FACTOR = 1.5
# Each saved denoiser with its compiled kernels takes several GB of disk; keep the
# most recently used ones (one per checkpoint, LoRAs and size) and delete older ones.
KEEP_SAVED = 2
# Written by Intel's GPU compiler (IGC) into the working directory during a compile.
COMPILER_LOG = "kernel.errors.txt"
# Denoisers of loaders ComfyUI still caches: only one keeps a compiled GPU model,
# since every compiled model lives in the same shared RAM.
_LIVE = weakref.WeakSet()


def _prepare(folder, arguments, precision):
    """Run the export helper with ``arguments`` ({xml} is the model path) into
    ``folder``, then compile the result once in a second helper so RF itself only
    ever loads compiled kernels from the cache."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.exists():  # left incomplete by an interrupted export or prune
        shutil.rmtree(folder)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        xml = str(Path(tmp) / "model.xml")
        _helper([xml if argument == "{xml}" else str(argument) for argument in arguments])
        # Publish both files together only after a successful trace.
        Path(tmp).rename(folder)
    # Compiled at its final path, which the kernel cache entries refer to. It runs in
    # the model's folder: Intel's GPU compiler writes kernel.errors.txt to the working
    # directory, which belongs with the saved model, not in the app folder.
    _helper(["compile", str(folder / "model.xml"), str(folder / "kernels"), precision], cwd=folder)


def _keep_compiler_log(folder, since):
    """Move a kernel.errors.txt that a compile in RF itself just wrote into the
    app folder (its working directory) into the saved model's folder."""
    log = Path.cwd() / COMPILER_LOG
    try:
        if log.stat().st_mtime >= since:
            shutil.move(log, folder / COMPILER_LOG)
    except OSError:
        pass


def _helper(arguments, cwd=APP_ROOT):
    import comfy.model_management as mm

    command = [sys.executable, "-m", "ruinedfooocus.backends.comfy.openvino_export", *arguments]
    # The module is found through PYTHONPATH when the helper runs outside the app folder.
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(APP_ROOT), environment.get("PYTHONPATH")])
    )
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(
            command,
            cwd=cwd,
            env=environment,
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


def ready(folder):
    """Whether a saved model is complete (its files can outlive a partial delete)."""
    return (folder / "model.xml").is_file() and (folder / "model.bin").is_file()


def _prune(current, keep=KEEP_SAVED):
    os.utime(current)
    saved = sorted(
        (entry for entry in current.parent.iterdir() if entry.is_dir()),
        key=lambda entry: entry.stat().st_mtime,
        reverse=True,
    )
    for entry in saved:
        if entry.name.startswith("tmp-delete-"):  # a file was briefly locked last time
            shutil.rmtree(entry, ignore_errors=True)
    saved = [entry for entry in saved if not entry.name.startswith("tmp")]
    for entry in saved[keep:]:
        if entry == current:
            continue
        # Windows refuses to rename a folder whose files OpenVINO still has open: an
        # entry in use stays whole instead of losing some of its files.
        doomed = entry.with_name(f"tmp-delete-{entry.name}")
        try:
            entry.rename(doomed)
        except OSError:
            continue
        shutil.rmtree(doomed, ignore_errors=True)


def call_spec(forward, args, kwargs):
    """(tensors, scalars) of one denoiser call, or None when it cannot be static.

    ``tensors`` lists (name, tensor) in call order; ``scalars`` holds the plain
    values (token counts, flags) that the trace bakes in.
    """
    import torch

    names = [name for name in inspect.signature(forward).parameters if name != "self"]
    # Positional arguments fill the leading parameters; the rest keep their defaults.
    bound = {**dict(zip(names, args, strict=False)), **kwargs}
    options = bound.pop("transformer_options", None) or {}
    if options.get("patches") or options.get("patches_replace"):
        return None
    tensors, scalars = [], {}
    for name, value in bound.items():
        if torch.is_tensor(value):
            tensors.append((name, value))
        elif value is None or isinstance(value, (bool, int, float, str)):
            if value is not None:
                scalars[name] = value
        elif isinstance(value, (list, tuple, dict)) and not value:
            continue
        else:
            return None  # ControlNet residuals, reference latents and the like
    if not tensors or tensors[0][0] != "x":
        return None
    return tensors, scalars


def _signature(tensors, scalars):
    parts = [f"{name}:{tuple(value.shape)}:{value.dtype}" for name, value in tensors]
    return ";".join(parts + [f"{k}={v!r}" for k, v in sorted(scalars.items())])


def denoiser_bytes(header):
    """Bytes of the denoiser's own tensors in a safetensors header (a checkpoint also
    holds text encoders and a VAE)."""
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    own = {k: v for k, v in tensors.items() if k.startswith("model.diffusion_model.")}
    return sum(end - start for start, end in (v["data_offsets"] for v in (own or tensors).values()))


def _require_ram(path, available=None):
    """Refuse to prepare when it would not fit: a laptop that runs out of RAM here
    freezes while Windows swaps, which is worse than a clear error."""
    import psutil

    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    need = PREPARE_RAM_FACTOR * denoiser_bytes(cached_safetensors_header(path))
    if available is None:
        available = psutil.virtual_memory().available
    if available < need:
        raise RuntimeError(
            f"Preparing {path.name} for the GPU needs about {need / 2**30:.1f} GB of free RAM "
            f"({available / 2**30:.1f} GB free). Close other programs and try again."
        )


def _compile(path, family, sample, scalars, loras=()):
    import openvino
    import torch

    from ruinedfooocus.features.models.model_identity import cached_file_sha256

    core = openvino.Core()
    device = core.get_property("GPU", "FULL_DEVICE_NAME")
    started = time.monotonic()
    hashes = data_path("cache", "hashes")
    digest = cached_file_sha256(path, hashes).lower()
    version = openvino.__version__.split("-")[0]
    identity = _signature(sample, scalars)
    if loras:
        identity += ";" + ";".join(
            f"{cached_file_sha256(lora, hashes).lower()}@{strength:g}" for lora, strength in loras
        )
    key = f"v3-{version}-{digest[:24]}-{hashlib.sha256(identity.encode()).hexdigest()[:16]}"
    folder = data_path("cache", "gpu-kernels", "openvino", key)
    if not ready(folder):
        _require_ram(path)
        names = " + ".join([path.name, *(Path(lora).name for lora, _ in loras)])
        shapes = ", ".join(f"{name} {tuple(value.shape)}" for name, value in sample)
        print(f"OpenVINO: preparing {names} for {device} ({shapes})", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            inputs = Path(tmp) / "inputs.pt"
            torch.save({name: value.detach().cpu() for name, value in sample}, inputs)
            spec = {
                "family": family,
                "order": [name for name, _ in sample],
                "scalars": scalars,
                "loras": [[str(lora), strength] for lora, strength in loras],
            }
            _prepare(folder, [path, "{xml}", inputs, json.dumps(spec)], FAMILIES[family])
    _prune(folder)
    core.set_property({"CACHE_DIR": str(folder / "kernels")})
    compile_started = time.time()
    compiled = core.compile_model(
        str(folder / "model.xml"), "GPU", {"INFERENCE_PRECISION_HINT": FAMILIES[family]}
    )
    _keep_compiler_log(folder, compile_started)
    print(
        f"OpenVINO: {path.name} ready on {device} "
        f"{compiled.get_property('EXECUTION_DEVICES')} in {time.monotonic() - started:.1f}s",
        flush=True,
    )
    return compiled


class _Denoiser:
    """DIFFUSION_MODEL wrapper; keeps one input signature compiled per loader."""

    def __init__(self, path, family, loras=()):
        self.path, self.family, self.loras = path, family, tuple(loras)
        self.identity = self.compiled = None
        _LIVE.add(self)

    def __call__(self, executor, *args, **kwargs):
        import torch
        import comfy.model_management as mm

        spec = call_spec(executor.class_obj._forward, args, kwargs)
        if spec is None:
            if self.loras:
                # RF's own copy has no LoRA applied: the runner redoes the job on
                # CPU from the original graph instead of returning unmerged results.
                raise RuntimeError("This call needs PyTorch with its LoRAs; using CPU")
            return executor(*args, **kwargs)
        tensors, scalars = spec
        batch = tensors[0][1].shape[0]

        def sample(value, i):
            return value[i : i + 1] if batch > 1 and value.shape[0] == batch else value

        first = [(name, sample(value, 0)) for name, value in tensors]
        identity = _signature(first, scalars)
        if self.identity != identity or self.compiled is None:
            # A new size: release the previous size's GPU models (they live in the
            # same shared RAM) before checking and preparing the new one.
            # Another model's loader may still sit in ComfyUI's cache with its own.
            for denoiser in _LIVE:
                denoiser.compiled = denoiser.identity = None
            RFOpenVINOVAEDecode.compiled.clear()
            gc.collect()
            self.compiled = _compile(self.path, self.family, first, scalars, self.loras)
            self.identity = identity
        outputs = []
        started = time.monotonic()
        for i in range(batch):
            mm.throw_exception_if_processing_interrupted()
            inputs = [
                sample(value, i).cpu().numpy()
                if not value.is_floating_point()
                else sample(value, i).float().cpu().numpy()
                for _, value in tensors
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
        x = tensors[0][1]
        return torch.cat(outputs).to(device=x.device, dtype=x.dtype)


def _family(weights, prefix, metadata):
    from comfy import model_detection

    config = model_detection.model_config_from_unet(weights, prefix, metadata=metadata)
    name = type(config).__name__ if config is not None else None
    if name not in FAMILIES:
        raise ValueError(f"No static OpenVINO export for {name or 'this model'}")
    return config, name


def mapped_model(path, manual_cast):
    """(ComfyUI base model, family) whose denoiser weights stay mapped from ``path``."""
    import torch
    from comfy import model_detection, utils

    weights, metadata = utils.load_torch_file(str(path), return_metadata=True)
    prefix = model_detection.unet_prefix_from_state_dict(weights)
    if not any(key.startswith(prefix) for key in weights):
        # As comfy.sd.load_diffusion_model_state_dict: a bare diffusion model whose
        # keys do not carry the guessed prefix (PixelDiT's "core.") uses none.
        prefix = ""
    config, family = _family(weights, prefix, metadata)
    dtypes = {t.dtype for k, t in weights.items() if k.startswith(prefix)}
    if len(dtypes) != 1 or dtypes.pop() not in (torch.bfloat16, torch.float16):
        raise ValueError("A static OpenVINO export needs BF16 or FP16 denoiser weights")
    dtype = next(t.dtype for k, t in weights.items() if k.startswith(prefix))
    cpu = torch.device("cpu")
    config.set_inference_dtype(dtype, manual_cast, device=cpu)
    base = config.get_model(weights, prefix, device=cpu)
    # Retain the safetensors mapping instead of copying the complete denoiser
    # into private CPU RAM alongside the GPU copy on shared-memory systems.
    base.load_model_weights(weights, prefix, assign=True)
    return base, family


class RFOpenVINOStatic:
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
        import folder_paths
        import torch
        from comfy import model_patcher
        from comfy.patcher_extension import WrappersMP

        path = Path(folder_paths.get_full_path_or_raise(folder, name))
        if path.suffix.lower() != ".safetensors":
            raise ValueError("Expected a safetensors file")
        merged = [
            (Path(folder_paths.get_full_path_or_raise("loras", lora)), float(strength))
            for lora, strength in (json.loads(loras) if loras else [])
        ]
        base, family = mapped_model(path, manual_cast=torch.float32)
        cpu = torch.device("cpu")
        patcher = model_patcher.ModelPatcher(base, load_device=cpu, offload_device=cpu)
        patcher.add_wrapper_with_key(
            WrappersMP.DIFFUSION_MODEL, "rf_openvino", _Denoiser(path, family, merged)
        )
        return (patcher,)


class RFCheckpointTextVAE:
    """CheckpointLoaderSimple without the diffusion model, whose MODEL output the
    saved denoiser replaces: the CPU never holds a second copy of it."""

    CATEGORY = "RuinedFooocus/image"
    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"ckpt_name": ("STRING",)}}

    def load(self, ckpt_name):
        import comfy.sd
        import folder_paths

        path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        out = comfy.sd.load_checkpoint_guess_config(
            path,
            output_vae=True,
            output_clip=True,
            output_model=False,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )
        return (None, out[1], out[2])


_vae_failed = set()


def _compile_vae(folder_name, path, shape):
    """A VAE decoder on the GPU for latents of ``shape`` (without the batch)."""
    import openvino

    from ruinedfooocus.features.models.model_identity import cached_file_sha256

    core = openvino.Core()
    started = time.monotonic()
    digest = cached_file_sha256(path, data_path("cache", "hashes")).lower()
    version = openvino.__version__.split("-")[0]
    key = f"vae2-{version}-{digest[:32]}-{'x'.join(map(str, shape))}"
    folder = data_path("cache", "gpu-kernels", "openvino-vae", key)
    if not ready(folder):
        print(f"OpenVINO: preparing the VAE decoder of {path.name}, latent {shape}", flush=True)
        _prepare(folder, ["vae", folder_name, path, "{xml}", json.dumps(list(shape))], "f32")
    _prune(folder)
    core.set_property({"CACHE_DIR": str(folder / "kernels")})
    # FP16 decodes these VAEs wrongly (Anima's Qwen image VAE: 72 % error on Iris
    # Xe; SDXL's VAE overflows); FP32 matches PyTorch and is still far faster.
    compile_started = time.time()
    compiled = core.compile_model(
        str(folder / "model.xml"), "GPU", {"INFERENCE_PRECISION_HINT": "f32"}
    )
    _keep_compiler_log(folder, compile_started)
    print(f"OpenVINO: VAE decoder ready in {time.monotonic() - started:.1f}s", flush=True)
    return compiled


class RFOpenVINOVAEDecode:
    """VAEDecode whose decoder runs on the GPU; any decode it cannot take runs as usual."""

    CATEGORY = "RuinedFooocus/image"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    compiled = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "vae_folder": (["vae", "checkpoints"],),
                "vae_name": ("STRING",),
            }
        }

    def decode(self, samples, vae, vae_folder, vae_name):
        import folder_paths
        import torch

        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        model = vae.first_stage_model
        path = folder_paths.get_full_path(vae_folder, vae_name)
        shape = tuple(latent.shape[1:])
        key = (path, shape)
        if path is None or key in _vae_failed:
            return (self._decoded(vae, latent),)
        try:
            if key not in self.compiled:
                self.compiled.clear()
                self.compiled[key] = _compile_vae(vae_folder, Path(path), shape)
        except Exception as error:  # noqa: BLE001 - decode on CPU instead
            _vae_failed.add(key)
            print(f"OpenVINO: VAE decoder unavailable ({error}); decoding on CPU.", flush=True)
            return (self._decoded(vae, latent),)
        compiled, original = self.compiled[key], model.decode

        def gpu_decode(z, output_buffer=None, **options):
            if tuple(z.shape[1:]) != shape:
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
