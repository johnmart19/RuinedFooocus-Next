"""Background removal through ComfyUI's own BiRefNet loader and RemoveBackground node."""

import ruinedfooocus.app.async_worker as worker
from ruinedfooocus.features.image_editing.controlnet import get_settings

DEFAULT_MODEL = "birefnet.safetensors"


class pipeline:
    pipeline_type = ["rembg"]
    model_hash = ""

    def parse_gen_data(self, gen_data):
        gen_data["original_image_number"] = gen_data["image_number"]
        gen_data["image_number"] = 1
        gen_data["show_preview"] = False
        if gen_data.get("input_image") is not None:
            gen_data["width"], gen_data["height"] = gen_data["input_image"].size
        return gen_data

    def load_base_model(self, name, hash=None):
        return

    def load_loras(self, loras):
        return

    def process(self, gen_data=None, callback=None):
        from ruinedfooocus.app.state import path_manager
        from ruinedfooocus.features.image_processing.native_background import remove_background

        image = gen_data.get("input_image")
        if image is None:
            raise ValueError("Add an image in Image tools to remove its background.")
        worker.check_interrupt(gen_data)
        force = get_settings(gen_data).get("force", False)
        if gen_data.get("controlnet") is None:
            force = gen_data.get("rembg_force", force)
        gen_data["rembg_force"] = force
        gen_data["rembg_native_model"] = gen_data.get("rembg_native_model") or DEFAULT_MODEL
        worker.add_result(gen_data["task_id"], "preview", (-1, "Removing background ...", None))
        image = remove_background(
            self, image, gen_data, path_manager, lambda: worker.check_interrupt(gen_data)
        )
        worker.check_interrupt(gen_data)
        if callback is not None:
            callback(1, 0, 0, 1, image)
        return [image]
