export type AppTab =
  "images" | "video" | "3d" | "audio" | "gallery" | "models" | "chat" | "settings";

export interface BackendInfo {
  url: string;
  token: string;
  status: "starting" | "ready" | "error" | "remote" | "stopped";
  is_remote: boolean;
  error?: string | null;
  logs: string[];
}

interface HealthInfo {
  status: string;
  version: string;
  comfy_revision: string;
  torch_platform: string;
  installed_torch?: string | null;
  installed_torch_kind?: string | null;
  cpu: boolean;
  offline: boolean;
  guest: boolean;
  api_enabled: boolean;
}

interface LocaleCatalogue {
  locale: string;
  locales: Record<string, { name: string; review: string }>;
  messages: Record<string, string>;
}

export interface ChoiceOption {
  label: string;
  value: string;
  /** Image models: what the model makes ("image" or "video"). */
  kind?: string;
  /** Models: false for the default one that a first Generate downloads. */
  installed?: boolean;
  /** Image models: only changes a given picture (Qwen Image Edit), so it is an Edit model. */
  edit_only?: boolean;
  /** Video, audio and 3D models: whether the model can start from a prompt. */
  /** A 3D model that needs a picture showing several sides of the character. */
  needs_views?: boolean;
  /** A 3D model with colours and fine detail (Pixal3D), not a bare shape. */
  detailed?: boolean;
  from_prompt?: boolean;
  /** Video, audio and 3D models: input media the model always needs. */
  needs?: string[];
  /** Video, audio and 3D models: all input media the model can take. */
  accepts?: string[];
  /** Video, audio and 3D models: the input combinations a workflow exists for. */
  ways?: string[][];
  /** audio.cpp models: language codes, or "auto" for any language. */
  languages?: string[];
  /** audio.cpp models: what it makes ("tts", "music", "sfx"...). */
  task?: string;
}

export interface BootstrapPayload {
  health: HealthInfo;
  /** This backend run (job numbers restart with each run). */
  server_run?: string;
  locale: LocaleCatalogue;
  default_image_url: string | null;
  defaults: Record<string, unknown>;
  checkpoints: ChoiceOption[];
  selected_checkpoint: string;
  /** The installed model for a picture with text, a photo, anime, or a quick try. */
  models_by_purpose?: Partial<Record<"text" | "photo" | "anime" | "quick", string>>;
  loras: string[];
  embeddings: string[];
  upscalers: string[];
  /** Upscalers that enlarge by exactly 2× or 4×, keyed by factor. */
  upscaler_factors?: Record<string, string[]>;
  /** Local chat models on disk (prompt rewrite and Chat need one); null if unknown. */
  chat_models_installed?: number | null;
  /** Whether Image to prompt has a local vision model (with its projector). */
  vision_model_installed?: boolean | null;
  /** Upscalers not on disk (they download on first use): size and estimated VRAM. */
  upscaler_downloads?: Record<string, { bytes: number | null; vram_bytes: number | null }>;
  hires_upscalers?: string[];
  controlnet_presets?: string[];
  samplers: string[];
  schedulers: string[];
  styles: string[];
  resolutions: string[];
  performance_presets: string[];
}

export interface SamplingRow {
  key: string;
  label: string;
  kind: "select" | "number" | "text" | "int" | "float" | "combo";
  value: string | number;
  choices?: string[];
  min?: number;
  max?: number;
  step?: number;
  info?: string;
  canReset?: boolean;
  sourceKind: string;
  sourceLabel: string;
  sourceTitle: string;
  sourceUrl: string | null;
}

export interface OptionVariant {
  when: Array<{ template: string; key: string; value?: unknown }>;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  default?: unknown;
  choices?: Array<string | number>;
}

export interface TemplateOptionItem {
  name: string;
  label: string;
  kind:
    | "BOOLEAN"
    | "INT"
    | "FLOAT"
    | "COMBO"
    | "STRING"
    | "COLOR"
    | "FILE"
    | "BOX"
    | "BOXES"
    | "CURVE"
    | "COLORS";
  /** Box layouts: the node's pixel grid. */
  canvas?: { width: number; height: number } | null;
  /** Crop regions: the area a template's crops span together (shown, not a limit). */
  extent?: { width: number; height: number } | null;
  /** audio.cpp: the model needs this value. */
  required?: boolean;
  /** audio.cpp FILE options: the media accepted (audio/*, video/*, image/*), or a
   * data file's extensions (.npy,.safetensors). */
  accept?: string;
  /** audio.cpp FILE options: "media" or "data" (a type-checked data file). */
  purpose?: string;
  /** audio.cpp data files: the upload URL that checks the file for this option. */
  upload?: string;
  /** audio.cpp: several values (a list of files or lines). */
  list?: boolean;
  /** audio.cpp: request, session (reloads the model) or adapter. */
  scope?: string;
  default: unknown;
  info: string | null;
  advanced: boolean;
  min: number | null;
  max: number | null;
  /** audio.cpp: the value must be greater than min, not equal to it. */
  exclusive_min?: boolean;
  step: number | null;
  choices: string[];
  multiline: boolean;
  targets: Array<{ template: string; key: string }>;
  modes: string[];
  /** An input several choices bring (SAM3D's stick radius under OpenPose and
   * SCAIL): each choice's own limits and default, while ``when`` holds. */
  variants?: OptionVariant[];
  /** Shown and sent only while one of these controls is set (an adapter's
   * strength needs an adapter). */
  /** Shown only while one of these is set (to ``value`` when given, else to anything). */
  requires?: Array<{ template: string; key: string; value?: unknown }>;
  /** Shown only while all of these hold (a switch's other side, a choice's input). */
  requires_all?: Array<{ template: string; key: string; value?: unknown }>;
}

export interface ModelConfigPayload {
  checkpoint: string;
  recommendedResolution?: string;
  /** Entries of ``resolutions`` the user saved and can remove. */
  saved_sizes?: string[];
  recommendedSize?: [number, number] | null;
  family: string;
  uses_cfg: boolean;
  pixel_space: boolean;
  is_sdxl: boolean;
  /** The ControlNet family (SDXL, Flux, QwenImage...) catalogue ControlNets must match. */
  control_family?: string | null;
  is_layered?: boolean;
  /** The model can make pictures whose edges meet. */
  seamless?: boolean;
  supports_yaml_recipe?: boolean;
  family_flags?: {
    is_sdxl?: boolean;
    is_krea?: boolean;
    is_moss?: boolean;
    is_hidream_o1?: boolean;
    is_qwen21?: boolean;
    supports_gligen_hypernetwork?: boolean;
    cfg_guidance_modes?: string[];
    moss_edit_formats?: string[];
  };
  /** A few-step LoRA known to make this model fast; lora is null until installed. */
  speed?: {
    lora: string | null;
    strength: number;
    steps: number;
    cfg: number;
    download: {
      url: string;
      filename: string;
      path_key: string;
      media: string;
      sha256: string;
      size: number;
    } | null;
  } | null;
  performance_choices: string[];
  selected_performance: string;
  sampling: {
    rows: SamplingRow[];
    hasOverrides?: boolean;
    source_summary?: string;
    [key: string]: unknown;
  };
  templates: {
    /** The workflow these options were built for ("" for Automatic). */
    picked?: string;
    modes: string[];
    mode_labels: string[];
    summary: string;
    /** Each workflow with the number of input images it reads. */
    workflows: Array<ChoiceOption & { images?: number }>;
    /** The mode Automatic will run for the current inputs (set by the page). */
    active_mode?: string;
    /** Automatic's workflow is still being worked out, or could not be (set by
     * the page): settings shown are the last confirmed ones, not interactive. */
    route_state?: "pending" | "failed" | "unresolved";
    route_error?: string;
    options: TemplateOptionItem[];
  };
  resolutions: string[];
  samplers: string[];
  schedulers: string[];
  image_guidance?: Record<string, unknown>;
  control_recipes?: string[];
  /** What ControlNet can take from a picture on this model: with the model's own workflow
   * or a ControlNet file. */
  control_guides?: Partial<
    Record<"canny" | "depth" | "sketch" | "recolour" | "control" | "alimama", "own" | "file">
  >;
  controlnet_presets?: string[];
  controlnet_models?: string[];
  lora_hooks?: {
    model?: boolean;
    clip?: boolean;
    modes?: string[];
    source_types?: string[];
    interpolations?: string[];
    max_sources?: number;
    choices?: Record<string, string[]>;
  };
  reference_adapter?: {
    modes: string[];
    models: Record<string, string[]>;
    visions: Record<string, string[]>;
  };
  hires_upscalers?: string[];
  /** False when the refining pass follows the workflow's own schedule. */
  hires_steps?: boolean;
  gligen_models?: string[];
  hypernetwork_models?: string[];
  refiner_models?: string[];
  /** Guidance controls the selected model uses (from image_guidance.FIELD_SCHEMA). */
  guidance_fields?: GuidanceField[];
  /** Tool preset name to its type (canny, depth, control, img2img...). */
  controlnet_preset_types?: Record<string, string>;
  union_types?: string[];
  depth_options?: {
    choices: Record<string, string[]>;
    defaults: Record<string, string | number>;
    resolution: { minimum: number; maximum: number; step: number };
  };
  output_formats?: Record<string, { bit_depths: string[]; color_spaces: string[] }>;
  components?: {
    rows?: Array<Record<string, unknown>>;
    [key: string]: unknown;
  } | null;
  /** A model not downloaded yet: the files Generate fetches first, their total size
   * and the memory the run needs (null while a size is unknown). */
  first_use?: {
    template: string;
    files: Array<{ name: string; folder: string; bytes: number | null }>;
    missing_bytes: number | null;
    vram_bytes: number | null;
  } | null;
  /** A video model's settings; null for image models. */
  media?: MediaSettings | null;
  /** audio.cpp models: the task, the options it needs and what it returns. */
  audiocpp?: {
    task: string;
    task_label: string;
    /** Multi-speaker models: speaker-tagged text the prompt box shows as its hint. */
    dialogue_example?: string | null;
    /** What the prompt box takes where the model reads it in a set form (HeartMuLa's tags). */
    prompt_hint?: string | null;
    required: string[];
    output: string;
    /** The model can play while it generates (a streaming mode). */
    streams?: boolean;
  } | null;
}

export interface MediaRange {
  default: number;
  min?: number;
  max?: number;
  step?: number;
}

export interface MediaSettings {
  kind: "video" | "audio" | "3d";
  /** One picture that shows every side of the subject. */
  needs_views?: boolean;
  template: string;
  length: MediaRange | null;
  frame_rate: MediaRange | null;
  duration?: MediaRange | null;
  from_image: boolean;
  from_prompt: boolean;
  from_video?: boolean;
  from_audio?: boolean;
  /** A video model that also takes the clip's last picture (with a start image). */
  end_image?: boolean;
  /** It runs only with both, a start and an end image. */
  needs_end_image?: boolean;
  /** Input media ("image", "video", "audio") every runnable template loads. */
  needs?: string[];
  /** Input media at least one runnable template loads. */
  accepts?: string[];
  /** The input combinations ([] = a prompt alone) a runnable template exists for. */
  ways?: string[][];
  /** Create inputs the template takes (positive, negative, width, steps, cfg...). */
  inputs?: string[];
}

export interface GuidanceField {
  key: string;
  label: string;
  /** model: guidance panel; lcm: lcm sampler; vae: tiled VAE; hires: Hires fix. */
  group: "model" | "lcm" | "vae" | "hires";
  kind: "number" | "toggle" | "choice" | "text";
  default: unknown;
  minimum?: number;
  maximum?: number;
  step?: number;
  placeholder?: string;
  hint?: string;
  choices?: Array<{ value: string; label: string }>;
  /** Shown only while another field has (is) or lacks (not) one of these values. */
  shown_when?: { key: string; is?: unknown[]; not?: unknown[] };
}

export interface GeneratedImageItem {
  path: string;
  filename: string;
  url: string;
  thumbnail_url?: string;
  /** "image" or "video". */
  kind?: string;
}

export interface GenerationJob {
  job_id: number;
  status: "queued" | "running" | "paused" | "completed" | "failed" | "cancelled";
  prompt: string;
  checkpoint: string;
  /** The page that started it; "api" for API clients. */
  origin?: "create" | "editor" | "chat" | "api";
  width: number;
  height: number;
  image_number: number;
  progress: number | null;
  status_text: string;
  preview_url: string | null;
  images: GeneratedImageItem[];
  text?: string | null;
  /** Seed saved with the first picture of a completed job ("use last seed"). */
  seed?: number | null;
  /** What the engine reported besides its files (audio.cpp: speakers, timings). */
  details?: Record<string, unknown> | null;
  error: string | null;
  /** Something to know about its results: they were saved in another folder. */
  notice?: string | null;
  created_at: number;
  finished_at: number | null;
}

interface EditorStep {
  artifact_id?: string;
  result_id?: string;
  operation_id?: string;
  kind?: string;
  path?: string;
  result_path?: string;
  url?: string;
  thumbnail_url?: string;
  frame?: { width: number; height: number };
}

interface GuidedWorkflowState {
  workflow: string;
  active: boolean;
  completed: boolean;
  current_step: number;
  steps: Array<{ id: string; label: string }>;
  background_path?: string;
}

export interface EditorSnapshot {
  session_id: string;
  revision: number;
  can_undo: boolean;
  can_redo: boolean;
  current: EditorStep;
  original: EditorStep;
  current_url: string;
  original_url: string;
  steps: EditorStep[];
  guided_workflow: GuidedWorkflowState | null;
}

/** A catalogue model an image tool could use, not on disk yet. */
export interface ToolDownload {
  key: string;
  label: string;
  filename: string;
  bytes: number | null;
  vram_bytes: number | null;
  /** ControlNets: the model families it controls and the recipe it serves. */
  families?: string[];
  recipe?: string;
}

export interface EditorCapabilities {
  /** Per tool (upscale, rembg, detect, segment, restore-seedvr2, wevisone...). */
  downloads?: Record<string, ToolDownload[]>;
  /** Installed models the simple start suggests: a quick one and the most thorough one. */
  edit_models?: { quick: string | null; best: string | null };
  upscalers: string[];
  installed_upscalers?: string[];
  /** File name -> the preset name Create shows for it. */
  upscaler_labels?: Record<string, string>;
  rembg_models: string[];
  depth_models: ChoiceOption[];
  vision_models: ChoiceOption[];
  segment_models?: ChoiceOption[];
  seedvr2_models: ChoiceOption[];
  wevisone_models?: ChoiceOption[];
  coco_classes: string[];
  depth_utilities: Array<{ id: string; label: string }>;
  filter_modes: Array<{ id: string; label: string }>;
  shader_effects: Array<{ value: string; label: string; min: number }>;
  curve_interpolations?: string[];
  composition_modes: string[];
  transform_operations?: string[];
  transform_fits?: string[];
  transform_interpolations?: string[];
  transform_fsr_versions?: string[];
  transform_rotations?: string[];
  transform_flips?: string[];
  transform_padding_styles?: string[];
  color_operations?: string[];
  color_blend_modes?: string[];
  color_transfer_methods?: string[];
  color_dithers?: string[];
  color_morphology_operations?: string[];
  mask_operations?: string[];
  mask_channels?: string[];
}

export interface GalleryItem {
  path: string;
  relative_path: string;
  filename: string;
  image_url: string;
  thumbnail_url: string;
  width?: number;
  height?: number;
  prompt: string;
  model: string;
  seed?: number;
  /** Deleting moves it to the Recycle Bin; its drive has one. */
  recycles?: boolean;
  /** "image", "video", "audio" or "3d". */
  kind?: string;
  /** A video's or audio clip's length in seconds. */
  duration?: number | null;
}

export interface InstalledModelItem {
  kind: string;
  name: string;
  display_name: string;
  family: string | null;
  /** Image models: only changes a given picture (Qwen Image Edit). */
  edit_only?: boolean;
  path: string;
  size_bytes: number | null;
  preview_url: string | null;
  /** Its only previews are rated mature: blurred until pointed at. */
  mature_preview?: boolean;
  trigger_words: string[];
  civitai_name?: string | null;
}

export interface CatalogueModelItem {
  key: string;
  /** The model's name without folder, extension or quantization. */
  name: string;
  /** Its quantization ("Q8_0"), or "" when the file name gives none. */
  quant?: string;
  category: string;
  filename: string;
  path_key: string;
  url: string;
  size_bytes: number | null;
  sha256: string | null;
  source: string | null;
  installed: boolean;
  preview_url: string | null;
}

export interface DownloadItem {
  id: string;
  filename: string;
  destination: string;
  url: string;
  status: "downloading" | "paused" | "completed" | "failed" | "cancelled";
  queued?: boolean;
  can_pause?: boolean;
  /** Restored after the app was closed mid-download: paused, Resume continues it. */
  interrupted?: boolean;
  received_bytes: number;
  total_bytes: number;
  bytes_per_sec: number;
  progress: number;
  error: string | null;
  /** The downloads this file is a part of (a split model's other parts, a projector). */
  parents?: string[];
  /** Set on an entry for the files a downloaded model still needs: Retry queues them. */
  companions_for?: string;
}

export interface AssistantItem {
  identity: string;
  label: string;
  name: string;
  system: string;
  revision: string | null;
  editable: boolean;
  avatar_url: string | null;
}

export interface ChatModelItem {
  name: string;
  path: string;
  evidence: Array<[string, string]>;
  /** Reads pictures itself (true), text-only (false), or a file RF does not know (null). */
  vision?: boolean | null;
  /** vision: a model made to read pictures, listed apart from chat models. */
  category?: "chat" | "vision";
  /** The installed projector named for a model dropped in by hand (choose it under
   * Projector to pair them). */
  suggested_projector?: string | null;
  /** The speculative-decoding drafter that runs beside this model, if installed. */
  drafter?: string | null;
  /** Every drafter for this model ("Built-in" for its own MTP head), best first. */
  drafters?: string[];
}
