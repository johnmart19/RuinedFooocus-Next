"""ONNX models on the graphics card when it has room, else on the CPU, with the same results.

The WebGPU add-on (onnxruntime-ep-webgpu, 17 MB) runs on AMD, NVIDIA and Intel through
Direct3D 12 or Vulkan: the anime tagger takes 0.35 s instead of 1.4-2.5 s on an RX 7900 XTX.
"""

import logging
import threading

from ruinedfooocus.features.image_processing import auxiliary_resources

GPU = "WebGpuExecutionProvider"
# "Graphics cards" that are the processor: Microsoft's stand-in (all that WSL offers, where a
# picture took 81 s instead of 1.5 s) and Mesa's.
SOFTWARE_VENDORS = (0x1414, 0x10005)
_registered = None


def _gpu_device():
    """The add-on's first graphics card, or None when it is missing or finds none."""
    global _registered
    import onnxruntime as ort

    if _registered is None:
        try:
            import onnxruntime_ep_webgpu

            ort.register_execution_provider_library(
                "rf-webgpu", onnxruntime_ep_webgpu.get_library_path()
            )
            _registered = True
        except Exception as error:  # Not installed (Python 3.10), or no driver for it.
            logging.info("ONNX models use the CPU: %s", error)
            _registered = False
    if not _registered:
        return None
    return next(
        (
            d
            for d in ort.get_ep_devices()
            if d.ep_name == GPU and d.device.vendor_id not in SOFTWARE_VENDORS
        ),
        None,
    )


def room_for(model_bytes):
    """Whether the card has the model's size and 3 GB more free: never at the expense of
    an image or chat model."""
    from ruinedfooocus.app import resource_monitor
    from ruinedfooocus.app.arguments import args
    from ruinedfooocus.packaging import backend_preferences

    if backend_preferences.force_cpu_for_auxiliary(args):
        return False
    vram = resource_monitor.sample().get("vram") or {}
    free = vram.get("free")  # None when the driver does not tell.
    return bool(free) and not vram.get("shared") and free > model_bytes + 3 * 1024**3


class OnnxModel:
    """One model file, opened on first use and closed when another job needs the card."""

    resource_group = "onnx"

    def __init__(self, path, size):
        self.path, self.size = str(path), int(size)
        self.session, self.on_gpu = None, False
        self._lock = threading.RLock()
        auxiliary_resources.register(self)

    def close(self):
        """Frees the card. On the CPU the session stays: reading it takes seconds."""
        with self._lock:
            if self.on_gpu:
                self.session, self.on_gpu = None, False

    def _open(self):
        import onnxruntime as ort

        device = _gpu_device() if room_for(self.size) else None
        if device is not None:
            try:
                options = ort.SessionOptions()
                options.log_severity_level = 3
                options.add_provider_for_devices([device], {})
                self.session = ort.InferenceSession(self.path, sess_options=options)
                self.on_gpu = True
                return
            except Exception as error:
                logging.warning("ONNX on the graphics card failed, using the CPU: %s", error)
        self.session = ort.InferenceSession(self.path, providers=["CPUExecutionProvider"])

    @auxiliary_resources.using
    def run(self, output, values):
        """The named output (else the last one) for the model's single input."""
        with self._lock:
            if self.session is None:
                self._open()
            names = [item.name for item in self.session.get_outputs()]
            wanted = output if output in names else names[-1]
            feed = {self.session.get_inputs()[0].name: values}
            try:
                return self.session.run([wanted], feed)[0]
            except Exception as error:
                if not self.on_gpu:
                    raise
                logging.warning("ONNX on the graphics card failed, using the CPU: %s", error)
                self.session, self.on_gpu = None, False
                import onnxruntime as ort

                self.session = ort.InferenceSession(self.path, providers=["CPUExecutionProvider"])
                return self.session.run([wanted], feed)[0]
