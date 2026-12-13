"""Pydantic v2 request and response schemas for the RuinedFooocus REST API."""

from typing import Any, Optional
from pydantic import BaseModel, Field


class LoraSelection(BaseModel):
    name: str
    strength: float = 1.0


class GenerationJobRequest(BaseModel):
    prompt: str = ""
    negative_prompt: str = ""
    checkpoint: Optional[str] = None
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
    auto_negative: bool = False
    comfy_template: str = ""
    comfy_template_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    output_format: Optional[str] = None
    img2img_image: Optional[str] = None
    img2img_strength: Optional[float] = None
    controlnet: Optional[dict[str, Any]] = None
    guidance: Optional[dict[str, Any]] = None
    reference_adapter: Optional[dict[str, Any]] = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ModelOverrideRequest(BaseModel):
    checkpoint: str
    action: str = "edit"
    field: Optional[str] = None
    value: Any = None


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
    action: str  # generate, edit, inpaint, upscale, rembg, depth-map, adjust-image, restore-seedvr2, segment, detect, compose, powerup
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


class StyleTextRequest(BaseModel):
    prompt: str = ""
    negative_prompt: str = ""
    styles: list[str] = Field(default_factory=list)


class OneButtonRequest(BaseModel):
    preset: str = "Standard"
    subject: str = ""
    insanity_level: int = Field(default=5, ge=1, le=10)
    checkpoint: Optional[str] = None


class VariationsRequest(BaseModel):
    prompt: str
    mode: str = "words"  # words | one_button | tokens
    count: int = Field(default=3, ge=1, le=9)
    checkpoint: Optional[str] = None


class RewriteRequest(BaseModel):
    prompt: str
    preset: str = ""
    model_type: str = ""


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


class CheckpointToolRequest(BaseModel):
    target_dtype: str = "fp16"  # fp16 | bf16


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
    stream: bool = True
    assistant: Optional[str] = None
    image_tool_mode: str = "text"  # text | preview | run
    attachments: list[str] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list)


class SettingsUpdateRequest(BaseModel):
    values: dict[str, Any] = Field(default_factory=dict)


class ProfileActionRequest(BaseModel):
    action: str  # switch | create | delete
    name: str
    copy_from: Optional[str] = None


class PathsUpdateRequest(BaseModel):
    paths: dict[str, Any] = Field(default_factory=dict)
