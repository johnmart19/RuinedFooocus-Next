import { COMPUTE_TEXT, MATRIX_KEYS, MEMORY_KEYS } from "./computeFields.ts";
import { FOLDER_LABELS } from "./folders.ts";

export type Section =
  "appearance" | "profiles" | "hardware" | "connections" | "security" | "library" | "maintenance";
export type HardwareTab = "processor" | "images" | "chat" | "tools";

export interface SearchItem {
  /** English; shown translated, found in both. */
  label: string;
  section: Section;
  tab?: HardwareTab;
  /** The row to show: its data-rf-field. */
  field?: string;
  /** Other words people type: everyday, technical and older names. */
  keywords: string;
  /** Its explanation, in English: found in the user's language too. */
  help?: string;
}

const row = (
  section: Section,
  field: string | undefined,
  label: string,
  keywords = "",
  tab?: HardwareTab,
): SearchItem => ({ section, field, label, keywords: `${keywords} ${field ?? ""}`, tab });
const chat = (field: string, label: string, keywords = "") =>
  row("hardware", field, label, keywords, "chat");

/** Every setting on the page, with the names people may search for. */
const SEARCH_ITEMS: SearchItem[] = [
  row(
    "appearance",
    "theme",
    "Theme",
    "color palette dark light mode black white night design look skin background",
  ),
  row("appearance", "theme_auto", "Follow the system's light and dark mode", "windows automatic"),
  row("appearance", "accent", "Accent color", "theme highlight button colour"),
  row("appearance", "glow", "Background glow", "theme gradient plain"),
  row("appearance", "corners", "Corners", "theme rounded square"),
  row("appearance", "spacing", "Spacing", "theme compact dense size"),
  row("appearance", "locale", "Language", "locale translation localization english german deutsch"),
  row("appearance", "font_scale", "Text scale", "font size zoom bigger smaller letters readable"),
  row("appearance", "show_mature", "Show mature content", "nsfw adult blur previews hidden"),
  row("profiles", "profiles", "Settings profiles", "next launch create delete switch"),
  row(
    "profiles",
    "path_checkpoints",
    "Model & output folders",
    "change folder images video audio save location path directory drive disk where pictures saved storage",
  ),
  row("profiles", "models_auto_sort", "Sort models into media folders automatically", "sorting"),
  row("profiles", "archive_folders", "Archive folders", "archive pictures outputs"),
  row("profiles", "meta_comment", "Metadata comment", "text details"),
  ...Object.entries(FOLDER_LABELS).map(([field, label]) =>
    row("profiles", field, label, "folder path model output"),
  ),
  row(
    "hardware",
    "matrix-image",
    "Supported on this PC",
    `gpu graphics card amd nvidia intel rocm cuda xpu openvino cpu vulkan hardware matrix image device backend background removal ${MATRIX_KEYS.join(" ")} llama_backend`,
    "processor",
  ),
  row(
    "hardware",
    "cpu_everywhere",
    "Use CPU for everything",
    "force processor no graphics card",
    "processor",
  ),
  row(
    "hardware",
    "unload_idle_minutes",
    "Free idle models after (minutes, 0 = never)",
    "unload memory vram ram game gaming",
    "images",
  ),
  row(
    "hardware",
    "preload_image_model",
    "Preload image model",
    "start ram faster first picture",
    "images",
  ),
  row(
    "hardware",
    "image_reserve_vram",
    "Graphics memory left for other programs",
    "memory reserved vram out of memory game",
    "images",
  ),
  row(
    "hardware",
    "image_vram_headroom",
    "Extra graphics memory kept free while loading",
    "memory vram headroom out of memory",
    "images",
  ),
  ...Object.entries({
    image_text_encoder_residency: "Text encoder after encoding",
    image_dynamic_vram: "Dynamic VRAM",
    image_async_offload: "Async offload streams",
    image_fast_disk: "Fast model loading",
    ...Object.fromEntries(Object.entries(COMPUTE_TEXT).map(([key, text]) => [key, text.label])),
  }).map(([field, label]) => ({
    ...row(
      "hardware",
      field,
      label,
      MEMORY_KEYS.includes(field)
        ? "comfyui memory vram out of memory"
        : "comfyui precision speed faster slow",
      "images",
    ),
    help: COMPUTE_TEXT[field]?.hint,
  })),
  chat("llm_n_ctx", "Context window", "tokens llama.cpp memory length forgets long chat"),
  chat("llm_mmap", "Loading chat models", "mmap memory-mapped fast"),
  chat("llm_use_model_defaults", "Use GGUF model sampling defaults", "temperature top_p"),
  chat("llm_chat_reasoning_mode", "Chat reasoning mode", "thinking"),
  chat("llm_chat_reasoning_effort", "Chat reasoning effort", "thinking"),
  chat("llm_rewrite_reasoning_mode", "Prompt rewrite reasoning mode", "thinking"),
  chat("llm_rewrite_reasoning_effort", "Prompt rewrite reasoning effort", "thinking"),
  chat("llm_review_rounds", "Review rounds", "picture check try again"),
  chat(
    "llm_speculation",
    "Speculative decoding",
    "drafter mtp speed faster slow n-gram tokens guessed llm_ngram_speculation llm_spec_profiles",
  ),
  chat("llm_n_gpu_layers", "Model layers on the graphics card (GPU layers)", "ngl offload"),
  chat("llm_batch_size", "Text read at once (batch size)", "batch ubatch"),
  chat("llm_kv_cache_type", "KV cache precision", "quantization"),
  chat("llm_flash_attn", "Flash attention"),
  chat("llama_moe_cache_cpu_share_enabled", "Enable MoE CPU cache sharing", "experts mixture"),
  chat("llama_server_args", "Extra llama.cpp arguments", "command line options flags"),
  chat("rag_embedding_model", "Documents and RAG", "embedding model pdf files"),
  chat(
    "rag_embedding_device",
    "Search documents on the processor only",
    "pdf embedding device cpu",
  ),
  chat("chat_diagnostics", "Chat model diagnostics", "runtime state projector"),
  row(
    "hardware",
    "native_update_channel",
    "Versions of ComfyUI and llama.cpp",
    "update updates upgrade comfyui llama.cpp versions channel pinned stable latest",
    "tools",
  ),
  row(
    "hardware",
    "startup_source_updates",
    "Automatically update RuinedFooocus",
    "git updates upgrade new version",
    "tools",
  ),
  row("hardware", "console", "Backend console", "logs output errors terminal", "tools"),
  row("hardware", "sculta", "Sculta mesh tools", "3d mesh step 3mf decimate", "tools"),
  row(
    "hardware",
    "raw_hardware",
    "System report",
    "raw hardware diagnostics support versions driver copy problem error help",
    "tools",
  ),
  row("connections", "civitai_key", "Civitai API key", "login download password account"),
  row("connections", "huggingface_token", "Hugging Face token", "login gated licence download"),
  row("connections", "download_parallel", "Downloads at once", "parallel queue simultaneous"),
  row(
    "connections",
    "download_speed_limit_mbps",
    "Speed limit (MB/s, all downloads together)",
    "bandwidth internet slow",
  ),
  row("connections", "startup_offline", "Start in offline mode", "network internet"),
  row(
    "connections",
    "startup_skip_dependency_install",
    "Skip startup dependency checks",
    "packages install",
  ),
  row("security", "startup_port", "Port", "address server default"),
  row("connections", "backend_url", "Backend URL", "remote connection token api another pc"),
  row("security", "startup_api", "OpenAI-compatible API", "v1 server"),
  row("security", "startup_mcp", "MCP server", "claude tools assistant"),
  row(
    "security",
    "startup_listen",
    "Allow other devices on your network",
    "lan phone tablet wifi remote listen",
  ),
  row("security", "require_login", "Ask for sign-in in the browser", "login password account"),
  row("security", "desktop_lock", "Also lock this desktop app at start", "password"),
  row("security", "accounts", "Accounts", "owner guest user password"),
  row("security", "api_keys", "API keys", "bearer key token"),
  row("security", "connections", "Active connections", "sessions signed in browsers"),
  row("security", "blocked_ips", "Blocked addresses", "ip block"),
  row("security", "tools", "Tools", "chat mcp api actions list"),
  row(
    "library",
    undefined,
    "Model Library",
    "models files duplicates missing parts cleanup quarantine restore imported autodetect",
  ),
  row(
    "maintenance",
    "unload_models",
    "Unload all models",
    "free memory vram ram empty out of memory",
  ),
  row(
    "maintenance",
    undefined,
    "Cache storage & actions",
    "clean clear delete free storage disk space full thumbnails",
  ),
  row("maintenance", "clean_uploads", "Delete uploaded files", "uploads thumbnails delete"),
  row(
    "maintenance",
    "reinstall_torch",
    "Reinstall PyTorch on next online launch",
    "torch repair broken fix install again",
  ),
];

/** Settings whose name, translated name or other words hold every typed word. */
export function searchSettings(query: string, t: (text: string) => string): SearchItem[] {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const scored = SEARCH_ITEMS.flatMap((item) => {
    const name = `${item.label} ${t(item.label)}`.toLowerCase();
    const all =
      `${name} ${item.keywords} ${item.keywords.replaceAll("_", " ")} ${item.help ? t(item.help) : ""}`.toLowerCase();
    if (!words.every((word) => all.includes(word))) return [];
    return [{ item, inName: words.every((word) => name.includes(word)) }];
  });
  return [...scored.filter((s) => s.inName), ...scored.filter((s) => !s.inName)].map((s) => s.item);
}
