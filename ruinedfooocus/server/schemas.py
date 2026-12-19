"""Pydantic v2 request and response schemas for the RuinedFooocus REST API."""

from typing import Literal, Any, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class LoraSelection(BaseModel):
    name: str
    strength: float = 1.0


# Names people (and older RF versions) use for job fields, and the field they mean.
JOB_FIELD_ALIASES = {
    "base_model_name": "checkpoint",
    "model": "checkpoint",
    "negative": "negative_prompt",
    "aspect_ratios_selection": "aspect_ratio",
    "performance_selection": "performance",
    "custom_steps": "steps",
    "sampler": "sampler_name",
    "style_selection": "styles",
    "seed_random": "random_seed",
}


class GenerationJobRequest(BaseModel):
    """A generation job. Unknown fields are refused, naming the field meant, instead
    of being ignored: a misspelt model field used to run the default model."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _known_fields(cls, values):
        if not isinstance(values, dict):
            return values
        unknown = [key for key in values if key not in cls.model_fields]
        if not unknown:
            return values
        import difflib
        import logging

        hints = []
        for key in unknown:
            meant = JOB_FIELD_ALIASES.get(key) or next(
                iter(difflib.get_close_matches(key, list(cls.model_fields), n=1)), None
            )
            hints.append(f"'{key}' (use '{meant}')" if meant else f"'{key}'")
        message = "Unknown field " + ", ".join(hints) + "."
        logging.getLogger("rf.api").warning("Generation job refused: %s", message)
        raise ValueError(message)

    prompt: str = ""
    negative_prompt: str = ""
    checkpoint: Optional[str] = None
    # Saved settings (PNG): reuse that image's model, sampling and size groups.
    preset_selection: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    aspect_ratio: Optional[str] = None
    performance: Optional[str] = None
    steps: Optional[int] = None
    cfg: Optional[float] = None
    sampler_name: Optional[str] = None
    scheduler: Optional[str] = None
    clip_skip: Optional[int] = None
    seed: int = -1
    random_seed: bool = True
    image_number: int = Field(default=1, ge=1, le=64)
    styles: list[str] = Field(default_factory=list)
    loras: list[LoraSelection] = Field(default_factory=list)
    scheduled_lora: Optional[dict[str, Any]] = None
    automatic_upscale: str = "Off"
    automatic_upscale_target: str = "Generated image"
    # Optional check: the selected upscaler must enlarge by exactly this factor.
    automatic_upscale_factor: Optional[int] = None
    auto_negative: bool = False
    comfy_template: str = ""
    comfy_template_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Video & audio models: length in frames, frame rate, audio seconds, and optional input media.
    video_length: Optional[int] = Field(default=None, ge=1, le=2000)
    video_frame_rate: Optional[float] = Field(default=None, gt=0, le=240)
    audio_duration: Optional[float] = Field(default=None, gt=0, le=600)
    # audio.cpp speech: play while it generates (models with a streaming mode).
    stream_audio: bool = False
    # Which page started the job ("create", "editor"); API clients leave it out.
    # Pages show and stop only their own jobs.
    origin: Optional[str] = Field(default=None, pattern=r"^(create|editor|chat)$")
    media_image: Optional[str] = None
    media_video: Optional[str] = None
    media_audio: Optional[str] = None
    media_voice: Optional[str] = None
    media_model: Optional[str] = None  # A 3D model file for a workflow that loads one.
    comfy_as_is: bool = False  # Run comfy_template as shipped, with its own models.
    output_format: Optional[str] = None
    output_bit_depth: Optional[str] = None
    output_color_space: Optional[str] = None
    output_crf: Optional[int] = None

    # Multi-image & Img2Img
    img2img_image: Optional[str] = None
    img2img_strength: Optional[float] = None
    reference_images: list[str] = Field(default_factory=list)

    # Hires Fix
    hires_enabled: bool = False
    hires_scale: Optional[float] = None
    hires_upscaler: Optional[str] = None
    hires_upscale_method: Optional[str] = None
    hires_steps: Optional[int] = None
    hires_denoise: Optional[float] = None
    hires_seed: Optional[int] = None

    # ControlNet / Guidance / Reference Adapter / Layout / Hypernetwork / Refiner / Layered
    controlnet: Optional[dict[str, Any]] = None
    cn_selection: Optional[str] = None
    cn_type: Optional[str] = None
    cn_model: Optional[str] = None
    cn_strength: Optional[float] = None
    cn_start: Optional[float] = None
    cn_stop: Optional[float] = None
    cn_depth_preprocess: Optional[str] = None
    cn_depth_model: Optional[str] = None
    control_recipe: Optional[str] = None
    guidance: Optional[dict[str, Any]] = None
    reference_adapter: Optional[dict[str, Any]] = None
    sdxl_refiner: Optional[dict[str, Any]] = None
    gligen: Optional[dict[str, Any]] = None
    hypernetwork: Optional[dict[str, Any]] = None
    qwen_layer_count: Optional[int] = None
    qwen_layer_source: Optional[str] = None  # image path to split into layers
    image_component_overrides: Optional[dict[str, Optional[str]]] = None
    model_recipe_path: Optional[str] = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ModelOverrideRequest(BaseModel):
    checkpoint: str
    action: str = "edit"
    field: Optional[str] = None
    value: Any = None
    performance: Optional[str] = None
    # The workflow the page has selected, so the returned options are that
    # workflow's and not Automatic's.
    workflow: str = ""


class GenerationDefaultsUpdate(BaseModel):
    values: dict[str, Any] = Field(default_factory=dict)


class ReplayRequest(BaseModel):
    path: str


class EditorSessionCreateRequest(BaseModel):
    source: str = "latest"  # "latest", "gallery", "upload"
    path: Optional[str] = None


class EditorPaintRequest(BaseModel):
    image_data: str  # data URL or base64 PNG
    save_to_gallery: bool = True


class EditorRunRequest(BaseModel):
    action: str
    prompt: str = ""
    negative_prompt: str = ""
    checkpoint: Optional[str] = None
    mask_data: Optional[str] = None
    strength: Optional[float] = None
    upscale_width: Optional[int] = None
    upscale_height: Optional[int] = None
    tool_resource: Optional[str] = None
    options: dict[str, Any] = Field(default_factory=dict)


class EditorWorkflowStartRequest(BaseModel):
    workflow: str  # "background_refine_upscale" or "refine_upscale"
    background: str = "image"  # new background from "image" (Gallery/upload) or "prompt"


class StyleTextRequest(BaseModel):
    prompt: str = ""
    negative_prompt: str = ""
    styles: list[str] = Field(default_factory=list)


class OneButtonRequest(BaseModel):
    """One Button Prompt; options left out take the chosen preset's values."""

    preset: str = "Standard"
    subject: str = ""  # optional free-text subject
    checkpoint: Optional[str] = None
    model_type: Optional[str] = None  # prompt format; default matches the checkpoint
    insanity_level: Optional[int] = Field(default=None, ge=1, le=10)
    subject_type: Optional[str] = None
    artist: Optional[str] = None
    image_type: Optional[str] = None
    image_mode_chance: Optional[int] = Field(default=None, ge=1, le=100)
    gender: Optional[str] = None
    subtype_object: Optional[str] = None
    subtype_humanoid: Optional[str] = None
    subtype_concept: Optional[str] = None
    given_subject: Optional[str] = None
    smart_subject: Optional[bool] = None
    given_outfit: Optional[str] = None
    given_type_of_image: Optional[str] = None
    prefix: Optional[str] = None
    suffix: Optional[str] = None
    antistring: Optional[str] = None
    prompt_enhance: Optional[str] = None


class VariationsRequest(BaseModel):
    prompt: str
    mode: str = "words"  # words | one_button | tokens
    count: int = Field(default=3, ge=1, le=8)  # variants besides the prompt itself
    strength: float = Field(default=10, ge=0, le=100)  # percent of words that may change
    checkpoint: Optional[str] = None


class RewriteRequest(BaseModel):
    prompt: str
    preset: str = ""
    model_type: str = ""


class QwenRewriteRequest(BaseModel):
    """Qwen Image 2.1's official prompt rewriter; images make it an edit rewrite."""

    prompt: str
    image_paths: list[str] = Field(default_factory=list)  # first is the primary
    max_tokens: int = Field(default=4096, ge=512, le=24000)


class CaptionRequest(BaseModel):
    image_path: str
    style: str = "Descriptive"
    extra_instructions: str = ""


class DownloadStartRequest(BaseModel):
    key: Optional[str] = None
    url: Optional[str] = None
    path_key: str = "path_checkpoints"
    filename: Optional[str] = None
    sha256: Optional[str] = None
    # images, video, audio or 3d: the media folder to save into (models/<media>/<type>).
    media: Optional[Literal["images", "video", "audio", "3d"]] = None


class PopularDownloadRequest(BaseModel):
    source: str
    entry: dict[str, Any]


class CheckpointToolRequest(BaseModel):
    target_dtype: str = "fp16"  # fp16 | bf16 | int8 | fp8


class ComponentOverridesRequest(BaseModel):
    overrides: dict[str, Optional[str]] = Field(default_factory=dict)


class AssistantSaveRequest(BaseModel):
    identity: Optional[str] = None
    name: str
    system: str = ""
    avatar_data: Optional[str] = None


class ChatLoadRequest(BaseModel):
    model: str
    projector: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: list[dict[str, Any]]
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repeat_penalty: Optional[float] = None
    min_p: Optional[float] = None
    reasoning_effort: Optional[str] = None
    stream: bool = True
    assistant: Optional[str] = None
    image_tool_mode: str = "text"  # text | preview | run
    # Which media Chat may make (video, 3d, audio); None keeps the old rule (all of
    # them with image actions on Run).
    media_tools: Optional[list[Literal["video", "3d", "audio"]]] = None
    # False: attached pictures are not read (they can still feed 3D or edits).
    vision: bool = True
    # After an image tool, the Chat model looks at the result (its own vision or the
    # Vision model) and says whether it matches the request.
    review_results: bool = True
    vision_reviewer: Optional[str] = None
    image_detail: str = "standard"  # standard | high
    force_image: bool = False
    update_create_prompt: bool = False
    attachments: list[str] = Field(default_factory=list)
    # The files' own names, in attachment order (stored uploads are renamed).
    attachment_names: list[str] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list)


class SettingsUpdateRequest(BaseModel):
    values: dict[str, Any] = Field(default_factory=dict)


class ProfileActionRequest(BaseModel):
    action: str  # switch | create | delete
    name: str
    copy_from: Optional[str] = None


class PathsUpdateRequest(BaseModel):
    paths: dict[str, Any] = Field(default_factory=dict)


class OfflineModeRequest(BaseModel):
    offline: bool


class HardwareTargetRequest(BaseModel):
    target_id: str


class CacheCleanRequest(BaseModel):
    category: Optional[str] = None


class TorchReinstallRequest(BaseModel):
    pending: bool = True
