"""Run the denoisers of ComfyUI graphs on an Intel GPU through OpenVINO.

Supported models (``openvino_static.FAMILIES``) loaded straight from a file use a
saved static denoiser and VAE decoder. Other sampler and guider inputs use
torch.compile's OpenVINO backend with PyTorch for unsupported operations. The
runner retries failed OpenVINO jobs once on CPU.
"""

from copy import deepcopy
import logging

NODE = "RFOpenVINOImageModel"
STATIC_NODE = "RFOpenVINOStatic"
CHECKPOINT_NODE = "RFCheckpointTextVAE"
VAE_NODE = "RFOpenVINOVAEDecode"
# Model nodes between loader and sampler that only change how sigmas map to
# timesteps (an object patch): they run unchanged on the static denoiser.
SAMPLING_NODES = (
    "ModelSamplingAuraFlow",
    "ModelSamplingSD3",
    "ModelSamplingDiscrete",
    "ModelSamplingContinuousEDM",
)
# Nodes that read a model only for its sampling settings (sigmas), never running it:
# they take the replacement too, or the checkpoint's own denoiser would still load.
SIGMA_NODES = ("BasicScheduler", "SDTurboScheduler", "BetaSamplingScheduler")
LOGGER = logging.getLogger(__name__)


def _samples(class_type):
    return class_type in ("KSampler", "KSamplerAdvanced", "SamplerCustom") or class_type.endswith(
        "Guider"
    )


def _link(value):
    return isinstance(value, list) and len(value) == 2 and value[1] == 0


def static_source(node_id, prompt):
    """A supported file loader feeding ``node_id``, or None.

    Returns (loader id, loader inputs for the static node, sampling node ids from
    the loader side). Model-only LoRAs with fixed strengths are merged into the
    saved denoiser, so a turbo LoRA's few-step, CFG 1 sampling runs on the GPU;
    anything else between loader and sampler keeps the general path.
    """
    import json

    loras, sampling = [], []
    node = prompt.get(node_id, {})
    while node.get("class_type") in ("LoraLoaderModelOnly", "LoraLoader", *SAMPLING_NODES):
        inputs = node.get("inputs", {})
        if not _link(inputs.get("model")):
            return None
        # A LoraLoader's text-encoder half stays in the graph (its CLIP output).
        if node["class_type"] in ("LoraLoaderModelOnly", "LoraLoader"):
            name, strength = inputs.get("lora_name"), inputs.get("strength_model")
            if not (
                isinstance(name, str)
                and name.lower().endswith(".safetensors")
                and isinstance(strength, (int, float))
                and not isinstance(strength, bool)
            ):
                return None
            if strength:
                loras.append([name, float(strength)])
        else:
            sampling.append(node_id)
        node_id = str(inputs["model"][0])
        node = prompt.get(node_id, {})
    inputs = node.get("inputs", {})
    if node.get("class_type") == "CheckpointLoaderSimple":
        folder, name = "checkpoints", inputs.get("ckpt_name")
    elif node.get("class_type") == "UNETLoader" and inputs.get("weight_dtype") == "default":
        folder, name = "diffusion_models", inputs.get("unet_name")
    else:
        return None
    if not isinstance(name, str) or not name.lower().endswith(".safetensors"):
        return None
    import folder_paths

    from ruinedfooocus.backends.comfy.openvino_static import FAMILIES
    from ruinedfooocus.features.generation.comfy_templates import native_class
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    path = folder_paths.get_full_path(folder, name)
    if not path or native_class(path) not in FAMILIES:
        return None
    header = {k: v for k, v in cached_safetensors_header(path).items() if k != "__metadata__"}
    # In a checkpoint only the denoiser's own tensors count (text encoders may be FP8).
    denoiser = {k: v for k, v in header.items() if k.startswith("model.diffusion_model.")}
    if {v.get("dtype") for v in (denoiser or header).values()} - {"BF16", "F16"}:
        return None
    source = {"folder": folder, "name": name}
    if loras:
        if any(not folder_paths.get_full_path("loras", lora) for lora, _ in loras):
            return None
        # Walked from the sampler down; ComfyUI applies them loader-first.
        source["loras"] = json.dumps(loras[::-1])
    return node_id, source, sampling[::-1]


def accelerated_prompt(prompt, *, general=True):
    """(graph, handled node ids) with each sampled model compiled, or None.

    ``general=False`` (Automatic on an Intel iGPU) accelerates only the supported
    file-backed models and leaves every other model on PyTorch CPU, where the
    general torch.compile route is slower than the CPU on integrated graphics.
    """
    sources = {}
    for key, node in prompt.items():
        model = node.get("inputs", {}).get("model")
        if _samples(node.get("class_type", "")) and isinstance(model, list) and len(model) == 2:
            sources.setdefault((str(model[0]), model[1]), []).append(key)
    if not sources:
        return None
    graph = deepcopy(prompt)
    next_id = max((int(key) for key in prompt if key.isdecimal()), default=0) + 1
    handled, loaders = set(), {}
    for (source, output), users in sources.items():
        found = static_source(source, prompt) if output == 0 else None
        if found:
            loader, inputs, sampling = found
            loaders[loader] = str(next_id)
            graph[str(next_id)] = {"class_type": STATIC_NODE, "inputs": inputs}
            previous = str(next_id)
            handled.add(previous)
            next_id += 1
            for node_id in sampling:  # copies, so other users of the originals keep them
                copy = deepcopy(prompt[node_id])
                copy["inputs"]["model"] = [previous, 0]
                graph[str(next_id)] = copy
                previous = str(next_id)
                handled.add(previous)
                next_id += 1
        elif general:
            previous = str(next_id)
            graph[previous] = {"class_type": NODE, "inputs": {"model": [source, output]}}
            handled.add(previous)
            next_id += 1
        else:
            continue
        for user in users:
            graph[user]["inputs"]["model"] = [previous, 0]
        handled.update(users)
        for node in graph.values():
            if node.get("class_type") in SIGMA_NODES and node["inputs"].get("model") == [
                source,
                output,
            ]:
                node["inputs"]["model"] = [previous, 0]
    if not handled:
        return None
    _drop_checkpoint_models(graph, loaders)
    if loaders:
        _gpu_vae_decode(graph, prompt)
    return graph, handled


def _uses(graph, node_id, output):
    return any(
        value == [node_id, output]
        for node in graph.values()
        for value in node.get("inputs", {}).values()
    )


def _only_for_text(graph, node_id):
    """Whether nothing samples with the model of a LoraLoader."""
    return graph[node_id]["class_type"] == "LoraLoader" and all(
        _only_for_text(graph, user)
        for user, node in graph.items()
        if [node_id, 0] in node.get("inputs", {}).values()
    )


def _drop_checkpoint_models(graph, loaders):
    """A checkpoint whose MODEL now only feeds nodes nothing runs loads just its text
    encoder and VAE: the CPU never holds a second copy of the denoiser. ``loaders``:
    {loader: the saved denoiser that replaces it}."""
    used = True
    while used:  # ComfyUI only runs nodes an output needs; drop orphaned model nodes
        used = False
        for node_id, node in list(graph.items()):
            model_node = node.get("class_type") in ("LoraLoaderModelOnly", *SAMPLING_NODES)
            if model_node and not _uses(graph, node_id, 0):
                del graph[node_id]
                used = True
    for loader, saved in loaders.items():
        for node_id, lora in graph.items():
            # A LoRA that is still there for its text encoder half needs some model: the
            # mapped one costs nothing, and its patched copy is never run.
            if lora.get("inputs", {}).get("model") == [loader, 0] and _only_for_text(
                graph, node_id
            ):
                lora["inputs"]["model"] = [saved, 0]
        node = graph.get(loader, {})
        if node.get("class_type") == "CheckpointLoaderSimple" and not _uses(graph, loader, 0):
            node["class_type"] = CHECKPOINT_NODE


def _gpu_vae_decode(graph, prompt):
    """VAE decodes from a VAE file or checkpoint run on the GPU too; the node decodes
    on CPU itself when it cannot, so a decode never fails the job."""
    for node in graph.values():
        vae = node.get("inputs", {}).get("vae")
        if node.get("class_type") != "VAEDecode" or not isinstance(vae, list):
            continue
        loader = prompt.get(str(vae[0]), {})
        inputs = loader.get("inputs", {})
        if loader.get("class_type") == "VAELoader" and isinstance(inputs.get("vae_name"), str):
            folder, name = "vae", inputs["vae_name"]
        elif loader.get("class_type") == "CheckpointLoaderSimple" and vae[1] == 2:
            folder, name = "checkpoints", inputs.get("ckpt_name")
        else:
            continue
        if isinstance(name, str):
            node["class_type"] = VAE_NODE
            node["inputs"].update(vae_folder=folder, vae_name=name)


def cpu_retry_fits(graph, available=None):
    """Whether redoing this job on the CPU fits in RAM. CPU PyTorch keeps BF16/FP16
    weights as FP32, so a model needs about twice its file size: an all-in-one
    10 GB checkpoint on a 20 GB laptop would only swap."""
    import os

    import folder_paths
    import psutil

    sizes = []
    for node in graph.values():
        if node.get("class_type") == STATIC_NODE:
            inputs = node["inputs"]
            path = folder_paths.get_full_path(inputs["folder"], inputs["name"])
            if path:
                sizes.append(os.path.getsize(path))
    if available is None:
        available = psutil.virtual_memory().available
    return available >= 2 * max(sizes, default=0)


def retry_on_cpu(result, nodes):
    events = getattr(result, "status_messages", ())
    return (
        not getattr(result, "success", False)
        and not any(event == "execution_interrupted" for event, _ in events)
        and any(
            event == "execution_error" and str(data.get("node_id")) in nodes
            for event, data in events
        )
    )


class RFOpenVINOImageModel:
    CATEGORY = "RuinedFooocus/image"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "compile_model"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    def compile_model(self, model):
        import openvino
        from comfy_api.torch_helpers import set_torch_compile_wrapper

        core = openvino.Core()
        if not any(device.split(".")[0] == "GPU" for device in core.available_devices):
            raise RuntimeError("OpenVINO did not find an Intel GPU")
        compiled = model.clone()
        set_torch_compile_wrapper(
            compiled, backend="openvino", options={"device": "GPU"}, dynamic=False
        )
        print(
            f"OpenVINO: {core.get_property('GPU', 'FULL_DEVICE_NAME')} requested for "
            f"{type(model.model.model_config).__name__}. "
            "Unsupported operations can run on CPU.",
            flush=True,
        )
        return (compiled,)
