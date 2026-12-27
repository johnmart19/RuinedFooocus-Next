"""Pydantic v2 request and response schemas for the RuinedFooocus REST API."""

from typing import Literal, Any
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class OneButtonRequest(BaseModel):
    """One Button Prompt; options left out take the chosen preset's values."""

    preset: str = "Standard"
    subject: str = ""  # optional free-text subject
    checkpoint: str | None = None
    model_type: str | None = None  # prompt format; default matches the checkpoint
    insanity_level: int | None = Field(default=None, ge=1, le=10)
    subject_type: str | None = None
    artist: str | None = None
    image_type: str | None = None
    image_mode_chance: int | None = Field(default=None, ge=1, le=100)
    gender: str | None = None
    subtype_object: str | None = None
    subtype_humanoid: str | None = None
    subtype_concept: str | None = None
    given_subject: str | None = None
    smart_subject: bool | None = None
    given_outfit: str | None = None
    given_type_of_image: str | None = None
    prefix: str | None = None
    suffix: str | None = None
    antistring: str | None = None
    prompt_enhance: str | None = None


class OneButtonPresetRequest(BaseModel):
    """A preset to save: a name, and the preset and options it is made from."""

    name: str
    options: OneButtonRequest


class StartupAssistantRequest(BaseModel):
    identity: str


class LoraSelection(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def _weight(cls, values):
        # Other programs and RF's saved settings say "weight": it was ignored, and the LoRA
        # ran at full strength.
        if isinstance(values, dict) and "weight" in values and "strength" not in values:
            values = {**values, "strength": values["weight"]}
            values.pop("weight")
        return values

    name: str
    strength: float = 1.0
    # Several characters in one picture: the LoRA acts only on its part of it, with
    # ``prompt`` as that character's own text (empty: the words its maker gives).
    place: Literal["", "left", "middle", "right"] = ""
    prompt: str = Field(default="", max_length=4000)
    # The character without its usual outfit: only its trigger and looks are added.
    own_clothes: bool = False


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


# ComfyUI's own limit for a side; and the smallest side a model draws.
MOST_PIXELS, LEAST_PIXELS = 16384, 64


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

    @field_validator("width", "height")
    @classmethod
    def _drawable(cls, value):
        if value and value < LEAST_PIXELS:
            raise ValueError(f"must be at least {LEAST_PIXELS} px")
        return value

    prompt: str = ""
    negative_prompt: str = ""
    checkpoint: str | None = None
    # Saved settings (PNG): reuse that image's model, sampling and size groups.
    preset_selection: str | None = None
    # What the PNG gives, as bits: 4 model, LoRAs and parts, 2 sampling, 1 size.
    preset_mode: int | None = Field(default=None, ge=1, le=7)
    # 0 or nothing: the saved size.
    width: int | None = Field(default=None, ge=0, le=MOST_PIXELS)
    height: int | None = Field(default=None, ge=0, le=MOST_PIXELS)
    aspect_ratio: str | None = None
    performance: str | None = None
    steps: int | None = Field(default=None, ge=1, le=1000)
    cfg: float | None = None
    sampler_name: str | None = None
    scheduler: str | None = None
    clip_skip: int | None = None
    seed: int = -1
    random_seed: bool = True
    # 0 keeps making images until the job is stopped.
    image_number: int = Field(default=1, ge=0, le=64)
    styles: list[str] = Field(default_factory=list)
    loras: list[LoraSelection] = Field(default_factory=list)
    scheduled_lora: dict[str, Any] | None = None
    automatic_upscale: str = "Off"
    automatic_upscale_target: str = "Generated image"
    # Optional check: the selected upscaler must enlarge by exactly this factor.
    automatic_upscale_factor: int | None = None
    auto_negative: bool = False
    # One Button writes a new prompt for every image, in place of ``prompt``.
    random_prompt: OneButtonRequest | None = None
    comfy_template: str = ""
    comfy_template_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Video & audio models: length in frames, frame rate, audio seconds, and optional input media.
    video_length: int | None = Field(default=None, ge=1, le=2000)
    video_frame_rate: float | None = Field(default=None, gt=0, le=240)
    audio_duration: float | None = Field(default=None, gt=0, le=600)
    # audio.cpp speech: play while it generates (models with a streaming mode).
    stream_audio: bool = False
    # Which page started the job ("create", "editor"); API clients leave it out.
    # Pages show and stop only their own jobs.
    origin: str | None = Field(default=None, pattern=r"^(create|editor|chat)$")
    media_image: str | None = None
    media_end_image: str | None = None  # The last picture of a video that starts from media_image.
    media_video: str | None = None
    media_audio: str | None = None
    media_voice: str | None = None
    media_model: str | None = None  # A 3D model file for a workflow that loads one.
    comfy_as_is: bool = False  # Run comfy_template as shipped, with its own models.
    output_format: str | None = None
    output_bit_depth: str | None = None
    output_color_space: str | None = None
    output_crf: int | None = None

    # Multi-image & Img2Img
    img2img_image: str | None = None
    img2img_strength: float | None = None
    reference_images: list[str] = Field(default_factory=list)

    # Hires Fix
    hires_enabled: bool = False
    hires_scale: float | None = None
    hires_upscaler: str | None = None
    hires_upscale_method: str | None = None
    hires_steps: int | None = None
    hires_denoise: float | None = None
    hires_seed: int | None = None
    face_detail: bool = False  # draw each face again at full size
    # The edges that meet, so that the picture repeats. Not together with Hires Fix, whose
    # second pass works in tiles.
    seamless: Literal["both", "x", "y"] | None = None

    # ControlNet / Guidance / Reference Adapter / Layout / Hypernetwork / Refiner / Layered
    controlnet: dict[str, Any] | None = None
    cn_selection: str | None = None
    cn_type: str | None = None
    cn_model: str | None = None
    cn_strength: float | None = None
    cn_start: float | None = None
    cn_stop: float | None = None
    cn_depth_preprocess: str | None = None
    cn_depth_model: str | None = None
    control_recipe: str | None = None
    guidance: dict[str, Any] | None = None
    reference_adapter: dict[str, Any] | None = None
    sdxl_refiner: dict[str, Any] | None = None
    gligen: dict[str, Any] | None = None
    hypernetwork: dict[str, Any] | None = None
    qwen_layer_count: int | None = None
    qwen_layer_source: str | None = None  # image path to split into layers
    image_component_overrides: dict[str, str | None] | None = None
    model_recipe_path: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ModelOverrideRequest(BaseModel):
    checkpoint: str
    action: str = "edit"
    field: str | None = None
    value: Any = None
    performance: str | None = None
    # The workflow the page has selected, so the returned options are that
    # workflow's and not Automatic's.
    workflow: str = ""


class GenerationDefaultsUpdate(BaseModel):
    values: dict[str, Any] = Field(default_factory=dict)


class ReplayRequest(BaseModel):
    path: str = ""
    text: str = Field(default="", max_length=100_000)  # parameters copied from Civitai


class SavedSizeRequest(BaseModel):
    family: str
    checkpoint: str | None = None
    name: str = ""
    width: int = 0
    height: int = 0
    selection: str = ""  # to remove: the size's entry in the list


class EditorSessionCreateRequest(BaseModel):
    source: str = "latest"  # "latest", "gallery", "upload"
    path: str | None = None


class EditorPaintRequest(BaseModel):
    image_data: str  # data URL or base64 PNG
    save_to_gallery: bool = True


EDITOR_ACTIONS = (
    "edit",
    "inpaint",
    "outpaint",
    "upscale",
    "rembg",
    "generate-background",
    "template",
    "depth-map",
    "detect",
    "segment",
    "restore-seedvr2",
    "adjust-image",
    "image-transform",
    "image-color",
    "image-mask",
    "compose",
    "image-composite",
    "image-grid",
)


class EditorRunRequest(BaseModel):
    # The usual actions; image filters and shaders are further ones, by their own names.
    action: str = Field(description="One of: " + ", ".join(EDITOR_ACTIONS) + ".")
    prompt: str = ""
    negative_prompt: str = ""
    checkpoint: str | None = None
    mask_data: str | None = None
    # How much is redrawn: 1 makes it new, 0.35 keeps the picture.
    strength: float | None = Field(default=None, gt=0, le=1)
    upscale_width: int | None = None
    upscale_height: int | None = None
    tool_resource: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)


class EditorWorkflowStartRequest(BaseModel):
    workflow: str  # "background_refine_upscale" or "refine_upscale"
    background: str = "image"  # new background from "image" (Gallery/upload) or "prompt"


class SongRequest(BaseModel):
    part: Literal["style", "lyrics", "notes"]
    # The music model the text is for.
    checkpoint: str = Field("", max_length=1000)
    style: str = Field("", max_length=8000)
    lyrics: str = Field("", max_length=20000)
    wish: str = Field("", max_length=2000)
    # A chat model of this PC, by the name or path Chat lists; empty takes the one in Settings.
    model: str = Field("", max_length=1000)


class StyleTextRequest(BaseModel):
    prompt: str = ""
    negative_prompt: str = ""
    styles: list[str] = Field(default_factory=list)


class VariationsRequest(BaseModel):
    prompt: str
    mode: str = "words"  # words | one_button | tokens
    count: int = Field(default=3, ge=1, le=8)  # variants besides the prompt itself
    strength: float = Field(default=10, ge=0, le=100)  # percent of words that may change
    checkpoint: str | None = None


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
    engine: str = "auto"  # auto, anime, vlm, florence, florence-large, brainblip or clip
    vision_model: str = "Auto"
    detail: Literal["standard", "high"] = "standard"
    anime_tagger: bool = True  # name the characters it recognizes
    target: str = ""  # the model to write for (prompt_targets.TARGETS); "" as it comes


class DownloadStartRequest(BaseModel):
    key: str | None = None
    url: str | None = None
    path_key: str = "path_checkpoints"
    filename: str | None = None
    sha256: str | None = None
    # images, video, audio or 3d: the media folder to save into (models/<media>/<type>).
    media: Literal["images", "video", "audio", "3d"] | None = None


class PopularDownloadRequest(BaseModel):
    source: str
    entry: dict[str, Any]


class CheckpointToolRequest(BaseModel):
    target_dtype: str = "fp16"  # fp16 | bf16 | int8 | fp8


class ComponentOverridesRequest(BaseModel):
    overrides: dict[str, str | None] = Field(default_factory=dict)


class AssistantSaveRequest(BaseModel):
    identity: str | None = None
    name: str
    system: str = ""
    avatar_data: str | None = None


class ChatLoadRequest(BaseModel):
    model: str
    projector: str | None = None
    # False: without the model's own picture reader when that is not downloaded yet.
    own_reader: bool = True


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[dict[str, Any]]
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    top_k: int | None = None
    repeat_penalty: float | None = None
    min_p: float | None = None
    reasoning_effort: str | None = None
    stream: bool = True
    assistant: str | None = None
    image_tool_mode: str = "text"  # text | preview | run
    # Memories about the user go into the system prompt (and the remember tool).
    memory: bool = False
    # Summarize the messages instead of answering (the page compacts the chat).
    compact: bool = False
    # Which media Chat may make (video, 3d, audio); None keeps the old rule (all of
    # them with image actions on Run).
    media_tools: list[Literal["video", "3d", "audio"]] | None = None
    # False: attached pictures are not read (they can still feed 3D or edits).
    vision: bool = True
    # After an image tool, the Chat model looks at the result (its own vision or the
    # Vision model) and says whether it matches the request.
    review_results: bool = True
    vision_reviewer: str | None = None
    # False: a picture reader of the model that is not downloaded stays so; another model
    # describes the pictures. Chat's page asks which one the user wants.
    own_reader: bool = True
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


class PathsUpdateRequest(BaseModel):
    paths: dict[str, Any] = Field(default_factory=dict)


class OfflineModeRequest(BaseModel):
    offline: bool


class HardwareTargetRequest(BaseModel):
    target_id: str


class CacheCleanRequest(BaseModel):
    category: str | None = None


class TorchReinstallRequest(BaseModel):
    pending: bool = True
