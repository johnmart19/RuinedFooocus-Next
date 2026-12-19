"""Run the denoisers of ComfyUI graphs on an Intel GPU through OpenVINO.

Direct Anima loaders use a saved static denoiser. Other sampler and guider inputs
use torch.compile's OpenVINO backend with PyTorch for unsupported operations.
The runner retries failed OpenVINO jobs once on CPU.
"""

from copy import deepcopy
import logging

NODE = "RFOpenVINOImageModel"
ANIMA_NODE = "RFOpenVINOAnima"
VAE_NODE = "RFOpenVINOVAEDecode"
LOGGER = logging.getLogger(__name__)


def _samples(class_type):
    return class_type in ("KSampler", "KSamplerAdvanced", "SamplerCustom") or class_type.endswith(
        "Guider"
    )


def _anima_source(node, prompt=None):
    """A direct Anima file loader, under model-only LoRAs with fixed strengths.

    The LoRAs are merged into the saved denoiser, so the turbo LoRA's few-step,
    CFG 1 sampling also runs on the GPU. Anything else between loader and sampler
    keeps the general path.
    """
    import json

    loras = []
    while node.get("class_type") == "LoraLoaderModelOnly" and prompt is not None:
        inputs = node.get("inputs", {})
        name, strength, model = (
            inputs.get("lora_name"),
            inputs.get("strength_model"),
            inputs.get("model"),
        )
        if not (
            isinstance(name, str)
            and name.lower().endswith(".safetensors")
            and isinstance(strength, (int, float))
            and not isinstance(strength, bool)
            and isinstance(model, list)
            and len(model) == 2
            and model[1] == 0
        ):
            return None
        if strength:
            loras.append([name, float(strength)])
        node = prompt.get(str(model[0]), {})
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
    from ruinedfooocus.features.generation.comfy_templates import native_class
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    path = folder_paths.get_full_path(folder, name)
    if path and native_class(path) == "Anima":
        header = cached_safetensors_header(path)
        if all(v.get("dtype") == "BF16" for k, v in header.items() if k != "__metadata__"):
            source = {"folder": folder, "name": name}
            if loras:
                if any(not folder_paths.get_full_path("loras", lora) for lora, _ in loras):
                    return None
                # Walked from the sampler down; ComfyUI applies them loader-first.
                source["loras"] = json.dumps(loras[::-1])
            return source
    return None


def accelerated_prompt(prompt, *, general=True):
    """(graph, handled node ids) with each sampled model compiled, or None.

    ``general=False`` (Automatic on an Intel iGPU) accelerates only direct Anima
    loaders and leaves every other model on PyTorch CPU, where the general
    torch.compile route is slower than the CPU on integrated graphics.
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
    handled = set()
    for (source, output), users in sources.items():
        wrapper_id = str(next_id)
        next_id += 1
        direct = _anima_source(prompt.get(source, {}), prompt) if output == 0 else None
        if direct:
            graph[wrapper_id] = {"class_type": ANIMA_NODE, "inputs": direct}
        elif general:
            graph[wrapper_id] = {"class_type": NODE, "inputs": {"model": [source, output]}}
        else:
            continue
        for user in users:
            graph[user]["inputs"]["model"] = [wrapper_id, 0]
        handled.update({wrapper_id, *users})
    if any(node.get("class_type") == ANIMA_NODE for node in graph.values()):
        # Anima's VAE decoder runs on the GPU too; the node decodes on CPU itself when
        # it cannot, so a decode never fails the job.
        for node in graph.values():
            vae = node.get("inputs", {}).get("vae")
            if node.get("class_type") != "VAEDecode" or not isinstance(vae, list):
                continue
            loader = prompt.get(str(vae[0]), {})
            name = loader.get("inputs", {}).get("vae_name")
            if loader.get("class_type") == "VAELoader" and isinstance(name, str):
                node["class_type"] = VAE_NODE
                node["inputs"]["vae_name"] = name
    return (graph, handled) if handled else None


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
