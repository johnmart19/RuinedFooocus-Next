"""Uploaded depth and normal maps for an edit; the original pixels stay a separate input."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

from ruinedfooocus.features.image_processing.image_geometry_tools import (
    FrozenPixels,
    capture_source,
)
from ruinedfooocus.features.image_processing.image_histogram import native_revision

KEY = "_editor_guide_request"
DENOISE_FIELD = "control_guide_denoise"


@dataclass(frozen=True)
class GuideSpec:
    kind: str
    convention: str
    projection: str
    producer: str
    source_id: str
    guide_id: str
    width: int
    height: int


@dataclass(frozen=True)
class UploadedGuideHandoff:
    owner_key: str
    source_sha256: str
    guide_sha256: str
    spec: GuideSpec


def _technical(value, key=""):
    hidden = {
        "owner_key",
        "session_id",
        "revision",
        "source_id",
        "guide_id",
        "source_frame_id",
        "guide_frame_id",
        "frame_id",
    }
    if isinstance(value, dict):
        return {
            name: _technical(child, name)
            for name, child in value.items()
            if name not in hidden and name not in ("path", "canonical_path")
        }
    if isinstance(value, (list, tuple)):
        if (
            "signature" in key
            and value
            and isinstance(value[0], str)
            and Path(value[0]).is_absolute()
        ):
            value = value[1:]
        return [_technical(child, key) for child in value]
    if key == "model" and isinstance(value, str) and Path(value).is_absolute():
        return Path(value).name
    return value


@dataclass(frozen=True)
class GuideRequest:
    handoff: UploadedGuideHandoff
    source: FrozenPixels
    guide: FrozenPixels
    denoise: float
    controls_json: str
    compatibility: object
    conversion_signatures: tuple = ()
    conversion_sources: tuple = ()

    def controls(self):
        return json.loads(self.controls_json)

    def metadata(self):
        channels = tuple(getattr(self.compatibility, "invert_channels", ()))
        return _technical(
            dict(
                purpose="original-source-controlled-edit",
                provenance="caller-declared-upload",
                source_sha256=self.handoff.source_sha256,
                guide_sha256=self.handoff.guide_sha256,
                source_signature=[],
                guide_signature=[],
                guide=asdict(self.handoff.spec),
                source_pixels=dict(
                    size=list(self.source.size),
                    dtype=self.source.dtype,
                    channels=self.source.channels,
                    color_space=self.source.color_space,
                ),
                guide_pixels=dict(
                    size=list(self.guide.size),
                    dtype=self.guide.dtype,
                    channels=self.guide.channels,
                    color_space=self.guide.color_space,
                ),
                denoise=self.denoise,
                source_pixel_sha256=self.source.source_sha256,
                guide_pixel_sha256=self.guide.source_sha256,
                alpha_policy="original source coverage restored after native decoding",
                control=self.compatibility.metadata(),
                controls=self.controls(),
                derived_guide=dict(
                    invert_channels=list(channels),
                    native_conversion="InvertMask per scalar channel before geometry"
                    if channels
                    else "none",
                    native_revision=native_revision() if channels else None,
                    native_sources=[
                        dict(file=name, sha256=sha) for name, sha in self.conversion_sources
                    ],
                    applications="once per request-owned working guide" if channels else "none",
                    spatial_flip=False,
                    reestimate=False,
                ),
            )
        )


def captured(data):
    request = data.get(KEY)
    if request is None:
        return None
    if not isinstance(request, GuideRequest):
        raise ValueError("Use a captured uploaded guide request, not a raw mapping.")
    return request


def automatic_source_plan(data):
    """Retain a supported source frame; uniformly fit oversized sources on Auto."""
    request = captured(data)
    if (
        request is None
        or data.get("resolution_auto") is not True
        or data.get("image_resize_mode", "preserve") != "preserve"
        or data.get("_image_size_plan") is not None
    ):
        return None
    from ruinedfooocus.features.generation.size_plan import SizePlan

    canvas = SizePlan.create(request.source.size, 1, alignment=16).canvas
    if max(canvas) <= 2048 and math.prod(canvas) <= 2048 * 2048:
        return dict(target=request.source.size, mode="preserve")
    from ruinedfooocus.features.image_processing.image_geometry_tools import output_size, parameters

    # Reuse the maintained contain plan, including side bounds for panoramas;
    # area-only scaling can otherwise leave an elongated source over-wide.
    fitted = output_size(
        request.source.size,
        parameters(
            dict(
                transform_operation="resize",
                transform_width=2048,
                transform_height=2048,
                transform_fit="contain",
            )
        ),
    )
    target = tuple(max(64, side) for side in fitted)
    SizePlan.create(target, 1, alignment=16, maximum=2048)
    return dict(target=target, mode="pad")


def automatic_source_size(data):
    plan = automatic_source_plan(data)
    return plan["target"] if plan is not None else None


def capture_request(data, *, store, owner, manager, family):
    """Shared capture hook; ordinary generation has no guide-specific changes."""
    if KEY not in data:
        return data
    request = validate_request(data, store=store, owner=owner, manager=manager, family=family)
    return dict(
        data,
        input_image=request_image(request.source),
        controlnet=request.controls(),
        control_recipe=request.compatibility.recipe,
        control_union_type=request.compatibility.union_type,
        **{DENOISE_FIELD: request.denoise},
    )


def capture_uploaded_guide_inputs(
    *, source, guide, kind, convention, denoise, data, manager, family, owner
):
    """Explicit API bytes have content ownership and never forge an Editor ticket."""
    import numpy as np
    from ruinedfooocus.features.gallery.editor_session import _json, _owner_key
    from ruinedfooocus.features.image_editing.guide_control_compat import validate_guide_control
    from ruinedfooocus.features.image_processing import mask_native

    if data.get("editor_context") is not None or data.get("_editor_operation") is not None:
        raise ValueError("Uploaded guides cannot borrow owned Editor tickets or context.")
    if type(denoise) not in (int, float) or not math.isfinite(denoise) or not 0 <= denoise <= 1:
        raise ValueError("Choose explicit edit denoise from zero through one.")
    declarations = {
        ("depth", "white-near"): "white-near",
        ("normal", "moge-opengl"): "native-opengl",
        ("normal", "moge-directx"): "native-directx",
        ("normal", "normal-bae"): "normalbae-scannet-camera",
    }
    if (kind, convention) not in declarations:
        raise ValueError(
            "Declare white-near depth, MoGe OpenGL/DirectX normals or NormalBae camera normals."
        )
    original, selected = capture_source(source), capture_source(guide)
    if (
        original.dtype != "uint8"
        or selected.dtype != "uint8"
        or original.color_space != "sRGB"
        or selected.color_space != "sRGB"
    ):
        raise ValueError("Controlled uploads require explicit 8-bit sRGB working pixels.")
    if original.size != selected.size:
        raise ValueError("The uploaded guide must match its original source frame exactly.")
    pixels = np.frombuffer(selected.pixels, dtype=np.uint8).reshape(
        selected.size[1], selected.size[0], selected.channels
    )
    if selected.channels == 1:
        pixels = np.repeat(pixels, 3, axis=-1)
    if kind == "depth" and (
        not np.array_equal(pixels[..., 0], pixels[..., 1])
        or not np.array_equal(pixels[..., 0], pixels[..., 2])
    ):
        raise ValueError(
            "Depth uploads must contain grayscale disparity, not a color visualization."
        )
    selected = capture_source(pixels[..., :3].copy())
    spec = GuideSpec(
        kind,
        declarations[(kind, convention)],
        "perspective",
        "explicit-upload",
        original.source_sha256,
        selected.source_sha256,
        *original.size,
    )
    binding = UploadedGuideHandoff(
        _owner_key(owner), original.source_sha256, selected.source_sha256, spec
    )
    controls = data.get("controlnet")
    if not isinstance(controls, dict) or data.get("inpaint_toggle") or controls.get("loopback"):
        raise ValueError(
            "Choose an explicit guide control without another mask or loopback source."
        )
    compatibility = validate_guide_control(manager, family, dict(controls), spec)
    signatures = mask_native.source_signatures() if compatibility.invert_channels else ()
    sources = tuple(
        (name, hashlib.sha256(Path(signature[0]).read_bytes()).hexdigest())
        for name, signature in zip(mask_native.FILES, signatures, strict=False)
    )
    if signatures and mask_native.source_signatures() != signatures:
        raise ValueError("The native conversion source changed during capture; submit again.")
    request = GuideRequest(
        binding,
        original,
        selected,
        float(denoise),
        _json(compatibility.controls),
        compatibility,
        signatures,
        sources,
    )
    return dict(
        data,
        input_image=request_image(original),
        controlnet=request.controls(),
        control_recipe=compatibility.recipe,
        control_union_type=compatibility.union_type,
        **{DENOISE_FIELD: float(denoise), KEY: request},
    )


def validate_request(data, *, store, owner, manager, family):
    request = captured(data)
    if request is None:
        raise ValueError("Capture the original source and its guide before controlled editing.")
    from ruinedfooocus.features.gallery.editor_session import _owner_key

    if request.handoff.owner_key != _owner_key(owner):
        raise PermissionError("This uploaded guide belongs to another request owner.")
    if (
        request.source.source_sha256 != request.handoff.source_sha256
        or request.guide.source_sha256 != request.handoff.guide_sha256
    ):
        raise ValueError("The uploaded source or guide content changed after capture.")
    size = (request.handoff.spec.width, request.handoff.spec.height)
    if request.source.size != size or request.guide.size != size or request.guide.channels != 3:
        raise ValueError("The captured original and guide must share the exact source frame.")
    if request.conversion_signatures:
        from ruinedfooocus.features.image_processing import mask_native

        if mask_native.source_signatures() != request.conversion_signatures:
            raise ValueError(
                "The native normal conversion source changed; capture the guide again."
            )
    request.compatibility.verify(manager, family, request.controls(), request.handoff.spec)
    return request


def request_image(pixels):
    import numpy as np
    from PIL import Image

    array = np.frombuffer(pixels.pixels, dtype=pixels.dtype).reshape(
        pixels.size[1], pixels.size[0], pixels.channels
    )
    return Image.fromarray(array[..., 0].copy() if pixels.channels == 1 else array.copy())
