"""Run the denoisers of ComfyUI graphs on an Intel GPU through OpenVINO.

Every model that feeds a sampler or a guider (images, video, 3D) is wrapped in one
node that compiles it with torch.compile's OpenVINO backend; operations OpenVINO
cannot run stay in PyTorch. If the compiled run fails, the runner repeats it on CPU.
"""

from copy import deepcopy
import logging

NODE = "RFOpenVINOImageModel"
LOGGER = logging.getLogger(__name__)


def _samples(class_type):
    return class_type in ("KSampler", "KSamplerAdvanced", "SamplerCustom") or class_type.endswith(
        "Guider"
    )


def accelerated_prompt(prompt):
    """(graph, handled node ids) with each sampled model compiled, or None."""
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
        graph[wrapper_id] = {"class_type": NODE, "inputs": {"model": [source, output]}}
        for user in users:
            graph[user]["inputs"]["model"] = [wrapper_id, 0]
        handled.update({wrapper_id, *users})
    return graph, handled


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
