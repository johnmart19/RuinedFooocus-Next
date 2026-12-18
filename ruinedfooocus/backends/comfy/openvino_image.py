"""Accelerate the denoiser of Anima ComfyUI text-to-image graphs."""

from copy import deepcopy
import logging

NODE = "RFOpenVINOImageModel"
LOGGER = logging.getLogger(__name__)


def accelerated_prompt(prompt):
    samplers = [
        (key, node["inputs"]) for key, node in prompt.items() if node["class_type"] == "KSampler"
    ]
    if len(samplers) != 1:
        return None
    sampler_id, inputs = samplers[0]
    model, latent = (inputs.get(key) for key in ("model", "latent_image"))
    if not all(isinstance(link, list) and len(link) == 2 for link in (model, latent)):
        return None
    if prompt.get(latent[0], {}).get("class_type") != "EmptyLatentImage":
        return None
    wrapper_id = str(max((int(key) for key in prompt if key.isdecimal()), default=0) + 1)
    graph = deepcopy(prompt)
    graph[wrapper_id] = {"class_type": NODE, "inputs": {"model": model.copy()}}
    graph[sampler_id]["inputs"]["model"] = [wrapper_id, 0]
    return graph, {sampler_id, wrapper_id}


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
        from comfy.supported_models import Anima

        if type(model.model.model_config) is not Anima:
            return (model,)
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
            f"OpenVINO: {core.get_property('GPU', 'FULL_DEVICE_NAME')} requested for Anima. "
            "Unsupported operations can run on CPU.",
            flush=True,
        )
        return (compiled,)
