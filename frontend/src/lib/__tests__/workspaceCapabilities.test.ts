import assert from "node:assert/strict";
import { describe, it } from "node:test";
import type { ChoiceOption, ModelConfigPayload, TemplateOptionItem } from "../../api/types.ts";
import {
  buildGenerationPayload,
  buildMediaWorkflowPayload,
  validateMediaWorkflow,
  type MediaWorkflowSummary,
} from "../requestBuilder.ts";
import {
  classifyCheckpoint,
  configFitsDraft,
  countSectionOverrides,
  replayTemplatePatch,
  resolveVariant,
  shownOptions,
  optionProblem,
  effectiveReader,
  isOptionActive,
  createDefaultDraft,
  deriveCapabilities,
  editorModels,
  filterCheckpointsForWorkspace,
  generateModels,
  inputLabels,
  reconcileDraftOnModelChange,
  validateGeneration,
  type WorkspaceDraft,
} from "../workspaceCapabilities.ts";

function makeBaseConfig(overrides: Partial<ModelConfigPayload> = {}): ModelConfigPayload {
  return {
    checkpoint: "sd_xl_base_1.0_0.9vae.safetensors",
    family: "SDXL",
    uses_cfg: true,
    pixel_space: false,
    is_sdxl: true,
    is_layered: false,
    supports_yaml_recipe: true,
    family_flags: {
      is_sdxl: true,
      supports_gligen_hypernetwork: true,
      cfg_guidance_modes: ["Off", "CFG-Zero*"],
    },
    performance_choices: ["Model Defaults", "Custom"],
    selected_performance: "Model Defaults",
    sampling: {
      rows: [
        {
          key: "custom_steps",
          label: "Steps",
          kind: "int",
          value: 30,
          sourceKind: "default",
          sourceLabel: "Default",
          sourceTitle: "Default",
          sourceUrl: null,
        },
        {
          key: "cfg",
          label: "CFG",
          kind: "float",
          value: 7.0,
          sourceKind: "default",
          sourceLabel: "Default",
          sourceTitle: "Default",
          sourceUrl: null,
        },
        {
          key: "sampler_name",
          label: "Sampler",
          kind: "select",
          value: "dpmpp_2m",
          choices: ["dpmpp_2m", "euler"],
          sourceKind: "default",
          sourceLabel: "Default",
          sourceTitle: "Default",
          sourceUrl: null,
        },
        {
          key: "scheduler",
          label: "Scheduler",
          kind: "select",
          value: "karras",
          choices: ["karras", "normal"],
          sourceKind: "default",
          sourceLabel: "Default",
          sourceTitle: "Default",
          sourceUrl: null,
        },
      ],
    },
    templates: {
      modes: ["Text to Image"],
      mode_labels: ["Text to image"],
      summary: "SDXL",
      workflows: [
        { value: "", label: "Automatic" },
        { value: "image_sdxl_simple", label: "SDXL Simple" },
      ],
      options: [],
    },
    resolutions: ["1024x1024", "1152x896", "Custom..."],
    recommendedResolution: "1024x1024",
    recommendedSize: [1024, 1024],
    samplers: ["dpmpp_2m", "euler"],
    schedulers: ["karras", "normal"],
    guidance_fields: [],
    hires_upscalers: ["Latent", "4x-UltraSharp"],
    refiner_models: ["sd_xl_refiner_1.0.safetensors"],
    gligen_models: ["gligen_sd14_textbox.safetensors"],
    hypernetwork_models: ["hyper.pt"],
    reference_adapter: {
      modes: ["none", "ip-adapter"],
      models: { "ip-adapter": ["ip-adapter_sdxl.bin"] },
      visions: { "ip-adapter": ["clip_vision_g.safetensors"] },
    },
    output_formats: {
      png: { bit_depths: ["8-bit"], color_spaces: ["sRGB"] },
      avif: { bit_depths: ["8-bit", "10-bit"], color_spaces: ["sRGB", "Display P3"] },
    },
    media: null,
    ...overrides,
  };
}

describe("workspace classification and filtering", () => {
  const checkpoints: ChoiceOption[] = [
    { value: "sd_xl_base_1.0_0.9vae.safetensors", label: "SDXL", kind: "image" },
    { value: "wan2.2_ti2v_5B_fp16.safetensors", label: "Wan 2.2", kind: "video" },
    { value: "triposplat_fp16.safetensors", label: "TripoSplat", kind: "3d" },
    { value: "ace_step_v1_3.5b.safetensors", label: "ACE-Step", kind: "audio" },
    { value: "audiocpp:kokoro_82m_q8_0", label: "Kokoro 82M (audio.cpp)", kind: "audio" },
  ];

  it("keeps edit models and video upscalers off the Generate pages", () => {
    const list: ChoiceOption[] = [
      { value: "anima", label: "Anima", kind: "image", edit_only: false },
      { value: "qwen_edit", label: "Qwen Edit", kind: "image", edit_only: true },
      { value: "wan", label: "Wan", kind: "video", from_prompt: true, ways: [[], ["image"]] },
      { value: "i2v", label: "I2V", kind: "video", from_prompt: false, ways: [["image"]] },
      { value: "relay", label: "RelayVSR", kind: "video", from_prompt: false, ways: [["video"]] },
      { value: "hunyuan", label: "3D", kind: "3d", from_prompt: false, ways: [["image"]] },
    ];
    const names = (workspace: "images" | "video" | "3d") =>
      generateModels(list, workspace, "comfyui").map((c) => c.value);
    assert.deepEqual(names("images"), ["anima"]);
    assert.deepEqual(names("video"), ["wan", "i2v"]);
    assert.deepEqual(names("3d"), ["hunyuan"]);
    assert.deepEqual(editorModels(list), [
      { value: "qwen_edit", label: "Qwen Edit", group: "Edit models" },
      { value: "anima", label: "Anima", group: "Image models" },
    ]);
    assert.deepEqual(editorModels(list, false), [{ value: "anima", label: "Anima" }]);
  });

  it("classifies models accurately across all 5 integrations", () => {
    assert.deepEqual(classifyCheckpoint("sd_xl_base_1.0_0.9vae.safetensors", { checkpoints }), {
      workspace: "images",
    });
    assert.deepEqual(classifyCheckpoint("wan2.2_ti2v_5B_fp16.safetensors", { checkpoints }), {
      workspace: "video",
    });
    assert.deepEqual(classifyCheckpoint("triposplat_fp16.safetensors", { checkpoints }), {
      workspace: "3d",
    });
    assert.deepEqual(classifyCheckpoint("ace_step_v1_3.5b.safetensors", { checkpoints }), {
      workspace: "audio",
      audioEngine: "comfyui",
    });
    assert.deepEqual(classifyCheckpoint("audiocpp:kokoro_82m_q8_0", { checkpoints }), {
      workspace: "audio",
      audioEngine: "audiocpp",
    });
  });

  it("keeps audio.cpp's musical models with the music, its voices under Speech", () => {
    const list = [
      { value: "ace.safetensors", label: "ACE", kind: "audio" },
      { value: "audiocpp:kokoro", label: "Kokoro", kind: "audio", task: "tts" },
      { value: "audiocpp:stable_audio@music", label: "Stable Audio", kind: "audio", task: "music" },
      { value: "audiocpp:woosh@sfx", label: "Woosh", kind: "audio" },
    ];
    const shown = (part: "comfyui" | "audiocpp") =>
      filterCheckpointsForWorkspace(list, "audio", part).map((c) => c.label);
    assert.deepEqual(shown("audiocpp"), ["Kokoro"]);
    assert.deepEqual(shown("comfyui"), ["ACE", "Stable Audio", "Woosh"]);
    const music = classifyCheckpoint("audiocpp:stable_audio@music", { checkpoints: list });
    assert.equal(music.audioEngine, "comfyui");
  });

  it("isolates ComfyUI Audio from Audio.cpp checkpoints", () => {
    const comfyAudio = filterCheckpointsForWorkspace(checkpoints, "audio", "comfyui");
    assert.deepEqual(
      comfyAudio.map((c) => c.value),
      ["ace_step_v1_3.5b.safetensors"],
    );

    const acpAudio = filterCheckpointsForWorkspace(checkpoints, "audio", "audiocpp");
    assert.deepEqual(
      acpAudio.map((c) => c.value),
      ["audiocpp:kokoro_82m_q8_0"],
    );
  });
});

describe("deriveCapabilities and stale guard", () => {
  it("uses a media model's own inputs for prompt, required media and sampling", () => {
    const media = (over: Record<string, unknown>) =>
      makeBaseConfig({
        checkpoint: "fun.safetensors",
        media: {
          kind: "video",
          template: "t",
          length: null,
          frame_rate: null,
          from_image: true,
          from_prompt: false,
          from_video: true,
          ...over,
        } as ModelConfigPayload["media"],
      });
    // Fun Control: a prompt plus a control video it always needs; an image is optional.
    const fun = deriveCapabilities(
      media({
        inputs: ["positive", "steps", "cfg"],
        needs: ["video"],
        accepts: ["image", "video"],
      }),
      "video",
      "comfyui",
      "fun.safetensors",
    );
    assert.equal(fun.supportsPrompt, true);
    assert.equal(fun.requiresMediaVideo, true);
    assert.equal(fun.requiresMediaImage, false);
    assert.equal(fun.supportsSampling, true);
    assert.deepEqual(inputLabels({ needs: ["video"], accepts: ["image", "video"] }, true), [
      "Text prompt",
      "Needs a video",
      "Optional image",
    ]);
    // A workflow with no sampler shows no sampling or CFG.
    const noSampler = deriveCapabilities(
      media({
        inputs: ["positive", "seed"],
        needs: ["image", "video"],
        accepts: ["image", "video"],
      }),
      "video",
      "comfyui",
      "fun.safetensors",
    );
    assert.equal(noSampler.supportsSampling, false);
    assert.equal(noSampler.supportsUsesCfg, false);
    assert.equal(noSampler.requiresMediaImage, true);
  });

  it("hides options only inpaint or outpaint templates use when generating images", () => {
    const option = (name: string, modes: string[]) => ({
      name,
      label: name,
      kind: "FLOAT",
      default: 1,
      info: null,
      advanced: false,
      min: null,
      max: null,
      step: null,
      choices: [],
      multiline: false,
      targets: [{ template: "t", key: name }],
      modes,
    });
    const config = makeBaseConfig();
    config.templates.options = [
      option("turbo", ["Text to Image", "Inpainting"]),
      option("strength", ["Inpainting"]),
      option("grow", ["Outpainting"]),
      option("any", []),
    ] as typeof config.templates.options;
    const caps = deriveCapabilities(config, "images", "comfyui", config.checkpoint);
    assert.deepEqual(
      caps.primaryTemplateOptions.map((o) => o.name),
      ["turbo", "any"],
    );
  });

  it("guards against stale model-config during model switching", () => {
    const sdxlCfg = makeBaseConfig();
    const caps = deriveCapabilities(sdxlCfg, "images", "comfyui", "anima-base-v1.0.safetensors");
    assert.equal(caps.isConfigStale, true);
    assert.equal(caps.supportsRefiner, false);
  });

  it("derives required input image for TripoSplat 3D", () => {
    const cfg = makeBaseConfig({
      checkpoint: "triposplat_fp16.safetensors",
      family: "TripoSplat",
      is_sdxl: false,
      media: {
        kind: "3d",
        template: "3d_triposplat_image_to_gaussian_splat",
        length: null,
        frame_rate: null,
        duration: null,
        from_image: true,
        from_prompt: false,
        from_video: false,
        from_audio: false,
        inputs: ["cfg", "model", "sampler_name", "scheduler", "seed", "steps"],
      },
    });
    const caps = deriveCapabilities(cfg, "3d", "comfyui", "triposplat_fp16.safetensors");
    assert.equal(caps.isImage, false);
    assert.equal(caps.supportsPrompt, false);
    assert.equal(caps.requiresMediaImage, true);
    assert.equal(caps.supportsStyles, false);
    assert.equal(caps.supportsControlNet, false);
  });

  it("strips sampling, size, templates, and image features for Audio.cpp", () => {
    const cfg = makeBaseConfig({
      checkpoint: "audiocpp:kokoro_82m_q8_0",
      family: "Kokoro 82M",
      is_sdxl: false,
      uses_cfg: false,
      performance_choices: [],
      selected_performance: "",
      sampling: { rows: [] },
      resolutions: [],
      templates: {
        modes: [],
        mode_labels: [],
        summary: "Kokoro TTS",
        workflows: [],
        options: [
          {
            name: "voice_id",
            label: "Voice id",
            kind: "COMBO",
            default: "af_heart",
            info: null,
            advanced: false,
            min: null,
            max: null,
            step: null,
            choices: ["af_heart", "am_adam"],
            multiline: false,
            targets: [{ template: "audiocpp", key: "voice_id" }],
            modes: [],
          },
        ],
      },
      media: {
        kind: "audio",
        template: "",
        length: null,
        frame_rate: null,
        duration: null,
        from_image: false,
        from_prompt: true,
        from_video: false,
        from_audio: false,
        inputs: ["positive", "seed"],
      },
    });
    const caps = deriveCapabilities(cfg, "audio", "audiocpp", "audiocpp:kokoro_82m_q8_0");
    assert.equal(caps.isAudioCpp, true);
    assert.equal(caps.supportsSize, false);
    assert.equal(caps.supportsSampling, false);
    assert.equal(caps.supportsWorkflowTemplates, false);
    assert.equal(caps.supportsNegative, false);
    assert.equal(caps.supportsPromptTools, false);
  });

  it("hides Size and omits width/height on ComfyUI Audio even when resolutions list is non-empty", () => {
    const cfg = makeBaseConfig({
      checkpoint: "ace_step_v1_3.5b.safetensors",
      family: "ACEStep",
      is_sdxl: false,
      resolutions: ["1024x1024", "Custom..."],
      media: {
        kind: "audio",
        template: "audio_ace_step_1_t2a_instrumentals",
        length: null,
        frame_rate: null,
        duration: { default: 30, min: 1, max: 1000, step: 0.1 },
        from_image: false,
        from_prompt: true,
        from_video: false,
        from_audio: true,
        inputs: [
          "cfg",
          "duration",
          "model",
          "positive",
          "sampler_name",
          "scheduler",
          "seed",
          "steps",
        ],
      },
    });
    const draft = createDefaultDraft();
    draft.checkpoint = "ace_step_v1_3.5b.safetensors";
    draft.prompt = "upbeat synth";

    const caps = deriveCapabilities(cfg, "audio", "comfyui", draft.checkpoint);
    assert.equal(caps.supportsSize, false);
    const payload = buildGenerationPayload(draft, caps, cfg);
    assert.equal("width" in payload, false);
    assert.equal("height" in payload, false);
  });

  it("gates negative prompt, CFG, Tiled VAE, and sampling shift from backend flags", () => {
    const cfg = makeBaseConfig({
      checkpoint: "ideogram_4.6_int8_convrot.safetensors",
      family: "Ideogram",
      is_sdxl: false,
      uses_cfg: false,
      pixel_space: true,
      image_guidance: { sampling_shift: false, cfg_norm: false, vae_decoding: false },
      guidance_fields: [
        {
          key: "lcm_noise",
          label: "LCM noise",
          group: "lcm",
          kind: "number",
          default: null,
        },
      ],
      sampling: {
        rows: [
          {
            key: "sampler_name",
            label: "Sampler",
            kind: "select",
            value: "lcm",
            choices: ["lcm", "euler"],
            sourceKind: "default",
            sourceLabel: "Default",
            sourceTitle: "Default",
            sourceUrl: null,
          },
        ],
      },
    });
    const draft = createDefaultDraft();
    draft.checkpoint = "ideogram_4.6_int8_convrot.safetensors";
    draft.negativePrompt = "blurry";
    draft.autoNegative = true;
    draft.cfgGuidanceMode = "TCFG";
    draft.pagScale = "2.5";
    draft.samplingShift = "3.0";
    draft.vaeTiled = true;
    draft.guidanceValues = { lcm_noise: 0.4 };

    const caps = deriveCapabilities(cfg, "images", "comfyui", draft.checkpoint);
    assert.equal(caps.supportsNegative, false);
    assert.equal(caps.supportsUsesCfg, false);
    assert.equal(caps.supportsTiledVae, false);
    assert.equal(caps.supportsSamplingShift, false);
    assert.equal(caps.isLcmSampler, true);

    const payload = buildGenerationPayload(draft, caps, cfg);
    assert.equal(payload.negative_prompt, "");
    assert.equal(payload.auto_negative, false);
    const g = payload.guidance as Record<string, unknown>;
    assert.equal(g.cfg_guidance_mode, "Off");
    assert.equal(g.vae_tiled, false);
    assert.equal("pag_scale" in g, false);
    assert.equal("sampling_shift" in g, false);
    assert.equal(g.lcm_noise, 0.4);
  });

  it("reference images on Automatic need a model that reads them", () => {
    const cfg = makeBaseConfig({
      checkpoint: "krea2.safetensors",
      family: "Krea2",
      is_sdxl: false,
    });
    const draft = createDefaultDraft();
    draft.checkpoint = "krea2.safetensors";
    draft.prompt = "a fox";
    const caps = deriveCapabilities(cfg, "images", "comfyui", draft.checkpoint);
    draft.referenceImages = [
      { path: "D:/in/style.png", url: "/u/1" },
    ] as WorkspaceDraft["referenceImages"];
    const issue = validateGeneration(draft, caps, cfg).find((i) => i.field === "workflowInputs");
    assert.ok(issue, "a model without an edit workflow would not see them");
    cfg.templates.modes = ["Text to Image", "Style Reference"];
    assert.equal(
      validateGeneration(draft, caps, cfg).some((i) => i.field === "workflowInputs"),
      false,
    );
  });

  it("requires layerSource image when supportsLayered is active", () => {
    const cfg = makeBaseConfig({
      checkpoint: "qwen-image-layered-Q5_K_M.gguf",
      family: "QwenImage",
      is_sdxl: false,
      is_layered: true,
    });
    const draft = createDefaultDraft();
    draft.checkpoint = "qwen-image-layered-Q5_K_M.gguf";
    const caps = deriveCapabilities(cfg, "images", "comfyui", draft.checkpoint);
    const issues = validateGeneration(draft, caps, cfg);
    assert.equal(issues[0]?.field, "layerSource");
  });
});

describe("reconcileDraftOnModelChange", () => {
  it("leaves unset options unset when a model loads", () => {
    const option = (name: string, def: unknown) => ({
      name,
      label: name,
      kind: "FLOAT" as const,
      default: def,
      info: null,
      advanced: false,
      min: 0,
      max: 2,
      step: null,
      choices: [],
      multiline: false,
      targets: [{ template: "audiocpp", key: name }],
      modes: [],
    });
    const config = makeBaseConfig();
    config.templates.options = [option("speed", 1), option("language", null)];
    const draft = { ...createDefaultDraft(), templateValues: { audiocpp: { speed: 1.2 } } };
    const { draft: next } = reconcileDraftOnModelChange(draft, config);
    assert.deepEqual(next.templateValues, { audiocpp: { speed: 1.2 } });
    const fresh = reconcileDraftOnModelChange(createDefaultDraft(), config);
    assert.deepEqual(fresh.draft.templateValues, {});
  });

  it("selects the preset that matches a reused size", () => {
    const config = makeBaseConfig({ resolutions: ["1024x1024 (1:1)", "1152x896", "Custom..."] });
    const draft = {
      ...createDefaultDraft(),
      width: 1152,
      height: 896,
      aspectRatio: "Custom...",
      followSize: false,
    };
    const { draft: next } = reconcileDraftOnModelChange(draft, config);
    assert.equal(next.aspectRatio, "1152x896");
    const square = reconcileDraftOnModelChange({ ...draft, width: 1024, height: 1024 }, config);
    assert.equal(square.draft.aspectRatio, "1024x1024 (1:1)");
  });

  it("clears unsupported refiner/workflow/gligen and clamps template options with notices", () => {
    const draft = createDefaultDraft();
    draft.checkpoint = "sd_xl_base_1.0_0.9vae.safetensors";
    draft.selectedWorkflow = "image_sdxl_simple";
    draft.refinerModel = "sd_xl_refiner_1.0.safetensors";
    draft.gligenModel = "gligen_sd14_textbox.safetensors";
    draft.aspectRatio = "1152x896";
    draft.templateValues = { next_tpl: { shift: 250 } };

    const nextConfig = makeBaseConfig({
      checkpoint: "wan2.2_ti2v_5B_fp16.safetensors",
      is_sdxl: false,
      family_flags: { supports_gligen_hypernetwork: false },
      resolutions: ["1280x704", "Custom..."],
      recommendedResolution: "1280x704",
      recommendedSize: [1280, 704],
      templates: {
        modes: ["Image to Video"],
        mode_labels: ["Image to video"],
        summary: "Wan 2.2",
        workflows: [{ value: "", label: "Automatic" }],
        options: [
          {
            name: "shift",
            label: "Shift",
            kind: "FLOAT",
            default: 5,
            info: null,
            advanced: true,
            min: 0,
            max: 100,
            step: 0.1,
            choices: [],
            multiline: false,
            targets: [{ template: "next_tpl", key: "shift" }],
            modes: [],
          },
        ],
      },
      media: {
        kind: "video",
        template: "video_wan2_2_5B_ti2v",
        length: { default: 121, min: 1, max: 16384, step: 4 },
        frame_rate: { default: 24, min: 1, max: 120, step: 1 },
        duration: null,
        from_image: true,
        from_prompt: true,
        from_video: true,
        from_audio: false,
        inputs: ["positive", "negative", "width", "height", "length", "frame_rate", "seed"],
      },
    });

    const { draft: updated, notices } = reconcileDraftOnModelChange(draft, nextConfig);
    assert.equal(updated.selectedWorkflow, "");
    assert.equal(updated.refinerModel, "");
    assert.equal(updated.gligenModel, "");
    assert.equal(updated.aspectRatio, "1280x704");
    assert.equal(updated.width, 1280);
    assert.equal(updated.height, 704);
    assert.equal(updated.videoLength, 121);
    assert.equal(updated.videoFrameRate, 24);
    assert.equal(updated.templateValues.next_tpl.shift, 100);
    assert.ok(notices.length >= 4);
  });
});

describe("buildGenerationPayload prevents cross-engine leaks", () => {
  it("omits image/video/width fields on Audio.cpp requests", () => {
    const cfg = makeBaseConfig({
      checkpoint: "audiocpp:kokoro_82m_q8_0",
      is_sdxl: false,
      performance_choices: [],
      sampling: { rows: [] },
      resolutions: [],
      templates: {
        modes: [],
        mode_labels: [],
        summary: "Kokoro",
        workflows: [],
        options: [
          {
            name: "voice_id",
            label: "Voice id",
            kind: "COMBO",
            default: "af_heart",
            info: null,
            advanced: false,
            min: null,
            max: null,
            step: null,
            choices: ["af_heart"],
            multiline: false,
            targets: [{ template: "audiocpp", key: "voice_id" }],
            modes: [],
          },
        ],
      },
      media: {
        kind: "audio",
        template: "",
        length: null,
        frame_rate: null,
        duration: null,
        from_image: false,
        from_prompt: true,
        inputs: ["positive", "seed"],
      },
    });
    const draft = createDefaultDraft();
    draft.checkpoint = "audiocpp:kokoro_82m_q8_0";
    draft.prompt = "Hello world";
    draft.selectedStyles = ["sai-anime"];
    draft.cnSelection = "Canny";
    draft.hiresEnabled = true;
    draft.width = 1280;

    const caps = deriveCapabilities(cfg, "audio", "audiocpp", draft.checkpoint);
    const payload = buildGenerationPayload(draft, caps, cfg);

    assert.equal(payload.checkpoint, "audiocpp:kokoro_82m_q8_0");
    assert.equal(payload.prompt, "Hello world");
    assert.equal("width" in payload, false);
    assert.equal("height" in payload, false);
    assert.equal("styles" in payload, false);
    assert.equal("guidance" in payload, false);
    assert.equal("cn_selection" in payload, false);
    assert.equal("hires_enabled" in payload, false);
    assert.equal("output_format" in payload, false);
    // An untouched option keeps the engine's default; a set one is sent.
    assert.deepEqual(payload.comfy_template_options, {});
    draft.templateValues = { audiocpp: { voice_id: "af_heart" }, stale_template: { x: 1 } };
    assert.deepEqual(buildGenerationPayload(draft, caps, cfg).comfy_template_options, {
      audiocpp: { voice_id: "af_heart" },
    });
  });

  it("omits image-only fields on ComfyUI Video requests", () => {
    const cfg = makeBaseConfig({
      checkpoint: "wan2.2_ti2v_5B_fp16.safetensors",
      is_sdxl: false,
      media: {
        kind: "video",
        template: "video_wan2_2_5B_ti2v",
        length: { default: 121, min: 1, max: 16384, step: 4 },
        frame_rate: { default: 24, min: 1, max: 120, step: 1 },
        duration: null,
        from_image: true,
        from_prompt: true,
        from_video: true,
        from_audio: false,
        inputs: ["positive", "negative", "width", "height", "length", "frame_rate", "seed"],
      },
    });
    const draft = createDefaultDraft();
    draft.checkpoint = "wan2.2_ti2v_5B_fp16.safetensors";
    draft.prompt = "ocean waves";
    draft.videoLength = 81;
    draft.videoFrameRate = 24;
    draft.selectedStyles = ["sai-cinematic"];
    draft.img2imgPath = "/tmp/img.png";
    draft.hiresEnabled = true;

    const caps = deriveCapabilities(cfg, "video", "comfyui", draft.checkpoint);
    const payload = buildGenerationPayload(draft, caps, cfg);

    assert.equal(payload.video_length, 81);
    assert.equal(payload.video_frame_rate, 24);
    assert.equal("styles" in payload, false);
    assert.equal("img2img_image" in payload, false);
    assert.equal("hires_enabled" in payload, false);
    assert.equal("loras" in payload, false);
  });
});

describe("validation helpers", () => {
  it("blocks TripoSplat 3D generation until input image is provided", () => {
    const cfg = makeBaseConfig({
      checkpoint: "triposplat_fp16.safetensors",
      is_sdxl: false,
      media: {
        kind: "3d",
        template: "3d_triposplat_image_to_gaussian_splat",
        length: null,
        frame_rate: null,
        duration: null,
        from_image: true,
        from_prompt: false,
        inputs: ["seed"],
      },
    });
    const draft = createDefaultDraft();
    draft.checkpoint = "triposplat_fp16.safetensors";
    const caps = deriveCapabilities(cfg, "3d", "comfyui", draft.checkpoint);

    const issues = validateGeneration(draft, caps, cfg);
    assert.equal(issues[0]?.field, "startImage");

    draft.startImage = { path: "uploads/test.png", url: "/media/test.png" };
    assert.equal(validateGeneration(draft, caps, cfg).length, 0);

    // Files to fetch first: fine online; offline it says so before it fails.
    cfg.first_use = {
      template: "t",
      files: [{ name: "a", folder: "vae", bytes: 1 }],
      missing_bytes: 1,
      vram_bytes: null,
    };
    assert.equal(validateGeneration(draft, caps, cfg).length, 0);
    assert.equal(validateGeneration(draft, caps, cfg, true)[0]?.field, "checkpoint");
  });

  it("blocks Audio.cpp voice conversion workflow when voice_ref is missing and builds clean payload", () => {
    const workflow: MediaWorkflowSummary = {
      template: "audiocpp:fish_drama3_small_iq3_xxs@clone",
      title: "Fish Drama 3",
      description: "Voice clone",
      tasks: ["Voice cloning"],
      makes: "audio",
      images: 0,
      videos: 0,
      audios: 1,
      models: 0,
      prompt: true,
      negative: false,
      voice_ref: true,
      installed: true,
      missing: [],
      options: [],
    };
    const err = validateMediaWorkflow(workflow, {
      sourceKind: "audio",
      sourcePath: "outputs/clip.wav",
      prompt: "Say hello",
      negative: "",
      values: {},
    });
    assert.equal(err, "Select a reference voice recording.");

    const payload = buildMediaWorkflowPayload(workflow, {
      sourceKind: "audio",
      sourcePath: "outputs/clip.wav",
      prompt: "Say hello",
      negative: "",
      voiceRefPath: "uploads/ref.wav",
      values: {},
    });
    assert.equal(payload.checkpoint, "audiocpp:fish_drama3_small_iq3_xxs@clone");
    assert.equal(payload.comfy_as_is, false);
    assert.equal(payload.media_audio, "outputs/clip.wav");
    assert.equal(payload.media_voice, "uploads/ref.wav");
  });

  it("sends a GPU mesh tool as its own engine with the 3D source", () => {
    const workflow: MediaWorkflowSummary = {
      template: "mesh:decimate",
      source_extensions: [".glb", ".obj", ".stl"],
      title: "Decimate",
      description: "",
      tasks: ["Mesh tools"],
      makes: "3d",
      images: 0,
      videos: 0,
      audios: 0,
      models: 1,
      prompt: false,
      negative: false,
      installed: true,
      missing: [],
      options: [
        {
          name: "percent",
          label: "Keep triangles (%)",
          kind: "INT",
          default: 50,
          info: null,
          advanced: false,
          min: 1,
          max: 99,
          step: 1,
          choices: [],
          multiline: false,
          targets: [{ template: "mesh_tools", key: "percent" }],
          modes: [],
        } as unknown as TemplateOptionItem,
      ],
    };
    const inputs = {
      sourceKind: "3d" as const,
      sourcePath: "outputs/model.glb",
      prompt: "",
      negative: "",
      values: { "mesh_tools:percent": 25 },
    };
    assert.equal(validateMediaWorkflow(workflow, { ...inputs, sourcePath: "mesh.GLB" }), null);
    assert.ok(validateMediaWorkflow(workflow, { ...inputs, sourcePath: "mesh.glb.spz" }));
    const payload = buildMediaWorkflowPayload(workflow, inputs);
    assert.equal(payload.checkpoint, "mesh:decimate");
    assert.equal(payload.comfy_template, "");
    assert.equal(payload.comfy_as_is, false);
    assert.equal(payload.media_model, "outputs/model.glb");
    assert.deepEqual(payload.comfy_template_options, { mesh_tools: { percent: 25 } });
  });

  it("counts section overrides accurately", () => {
    const draft = createDefaultDraft();
    draft.hiresEnabled = true;
    draft.freeuV2 = true;
    draft.lcmSampler = true;
    draft.selectedLoras = [{ name: "detail.safetensors", strength: 0.7 }];
    draft.refinerModel = "sdxl_refiner.safetensors";
    draft.hypernetworkModel = "hn.pt";
    draft.gligenModel = "gligen.safetensors";
    draft.autoNegative = true;
    draft.outputFormat = "webp";
    const counts = countSectionOverrides(draft, makeBaseConfig({ is_sdxl: true }));
    assert.equal(counts.hires, 1);
    assert.equal(counts.guidance, 1);
    assert.equal(counts.models, 3);
    assert.equal(counts.conditioning, 1);
    assert.equal(counts.extras, 2);
  });
});

describe("input field hints", () => {
  it("says whether an input is needed, optional, or only used with another", async () => {
    const { inputFieldHint } = await import("../workspaceCapabilities.ts");
    const wan = {
      needs: [],
      accepts: ["image", "video"],
      ways: [[], ["image"], ["image", "video"]],
    };
    assert.equal(inputFieldHint(wan, "image"), "Optional.");
    assert.equal(inputFieldHint(wan, "video"), "Optional; used only together with a start image.");
    const oneOf = { needs: [], accepts: ["image", "video"], ways: [["image"], ["video"]] };
    assert.equal(inputFieldHint(oneOf, "video"), "One of the inputs this model needs.");
    assert.equal(inputFieldHint({ needs: ["video"], ways: [["video"]] }, "video"), null);
  });
});

describe("settings behind a ComfyUI switch", () => {
  const enhancer = {
    requires: [{ template: "t", key: "switch", value: true }],
  };
  it("show only while the switch has the value that runs them", () => {
    const read = (values: Record<string, unknown>) => (_template: string, key: string) =>
      values[key];
    assert.equal(isOptionActive(enhancer, read({})), false);
    assert.equal(isOptionActive(enhancer, read({ switch: false })), false);
    assert.equal(isOptionActive(enhancer, read({ switch: true })), true);
    const offSide = { requires: [{ template: "t", key: "switch", value: false }] };
    assert.equal(isOptionActive(offSide, read({ switch: false })), true);
  });
});

describe("only settings the run can use are counted and sent", () => {
  const T = "image_sensenova_u16_t2i";
  const opt = (
    name: string,
    kind: string,
    value: unknown,
    extra: Record<string, unknown> = {},
  ) => ({
    name,
    label: name,
    kind,
    default: value,
    info: null,
    advanced: false,
    min: null,
    max: null,
    step: null,
    choices: [],
    multiline: false,
    targets: [{ template: T, key: name }],
    modes: [],
    ...extra,
  });
  const sensenova = () => {
    const config = makeBaseConfig();
    config.templates.options = [
      opt("Turbo Mode?", "BOOLEAN", false),
      opt("Int (Steps)", "INT", 8, {
        requires: [{ template: T, key: "Turbo Mode?", value: true }],
      }),
      opt("Int (Setps)", "INT", 50, {
        requires_all: [{ template: T, key: "Turbo Mode?", value: false }],
      }),
      opt("18:11.sampling_mode", "COMBO", "on", { advanced: true, choices: ["on", "off"] }),
      opt("18:11.sampling_mode.temperature", "FLOAT", 1, {
        advanced: true,
        requires_all: [{ template: T, key: "18:11.sampling_mode", value: "on" }],
      }),
    ] as typeof config.templates.options;
    return config;
  };
  const payload = (values: Record<string, unknown>) => {
    const config = sensenova();
    const caps = deriveCapabilities(config, "images", "comfyui", config.checkpoint);
    const draft = {
      ...createDefaultDraft(),
      checkpoint: config.checkpoint,
      prompt: "p",
      templateValues: { [T]: values },
    };
    return {
      sent: buildGenerationPayload(draft, caps, config).comfy_template_options,
      counted: countSectionOverrides(draft, config).template,
    };
  };

  it("Turbo off: the turbo-only steps are neither counted nor sent", () => {
    assert.deepEqual(payload({ "Int (Steps)": 9 }), { sent: {}, counted: 0 });
    assert.deepEqual(payload({ "Int (Setps)": 55 }), {
      sent: { [T]: { "Int (Setps)": 55 } },
      counted: 1,
    });
  });

  it("Turbo on: the normal steps are dropped, the turbo ones sent", () => {
    assert.deepEqual(payload({ "Turbo Mode?": true, "Int (Setps)": 55 }), {
      sent: { [T]: { "Turbo Mode?": true } },
      counted: 1,
    });
    assert.deepEqual(payload({ "Turbo Mode?": true, "Int (Steps)": 9 }).sent, {
      [T]: { "Turbo Mode?": true, "Int (Steps)": 9 },
    });
  });

  it("a choice left at its default keeps its own inputs", () => {
    assert.deepEqual(payload({ "18:11.sampling_mode.temperature": 0.7 }).sent, {
      [T]: { "18:11.sampling_mode.temperature": 0.7 },
    });
    assert.deepEqual(
      payload({ "18:11.sampling_mode": "off", "18:11.sampling_mode.temperature": 0.7 }).sent,
      { [T]: { "18:11.sampling_mode": "off" } },
    );
  });

  it("an explicit false or zero is a value, not unset", () => {
    const read = effectiveReader(
      [{ default: true, targets: [{ template: T, key: "a" }] }],
      (_t, key) => ({ a: false })[key],
    );
    assert.equal(read(T, "a"), false);
  });
});

describe("a sampling edit keeps the selected workflow", () => {
  const W = "image_anima_lllite_depth_control_to_image";
  const output = {
    name: "output",
    label: "Output type",
    kind: "COMBO",
    default: "depth",
    info: null,
    advanced: false,
    min: null,
    max: null,
    step: null,
    choices: ["depth", "sky_mask"],
    multiline: false,
    targets: [{ template: W, key: "output" }],
    modes: [],
  };
  const forWorkflow = (picked: string, cfg = 3.5) => {
    const config = makeBaseConfig();
    config.templates.picked = picked;
    config.templates.workflows = [{ value: W, label: "Depth" }] as ChoiceOption[];
    config.templates.options = (picked === W ? [output] : []) as typeof config.templates.options;
    config.sampling.rows = config.sampling.rows.map((row) =>
      row.key === "cfg" ? { ...row, value: cfg } : row,
    );
    return config;
  };
  const edited = () => ({
    ...createDefaultDraft(),
    checkpoint: makeBaseConfig().checkpoint,
    prompt: "p",
    selectedWorkflow: W,
    templateValues: { [W]: { output: "sky_mask" } },
  });

  it("a response for the selected workflow keeps its options and is sent", () => {
    const config = forWorkflow(W, 4.5);
    const draft = edited();
    assert.equal(configFitsDraft(config, draft), true);
    const { draft: next } = reconcileDraftOnModelChange(draft, config);
    const caps = deriveCapabilities(config, "images", "comfyui", config.checkpoint);
    const sent = buildGenerationPayload(next, caps, config);
    assert.equal(sent.comfy_template, W);
    assert.deepEqual(sent.comfy_template_options, { [W]: { output: "sky_mask" } });
    assert.equal(countSectionOverrides(next, config).template, 1);
  });

  it("a response built for Automatic, another model or a late pick is refused", () => {
    const draft = edited();
    assert.equal(configFitsDraft(forWorkflow(""), draft), false);
    assert.equal(
      configFitsDraft({ ...forWorkflow(W), checkpoint: "other.safetensors" }, draft),
      false,
    );
    assert.equal(configFitsDraft(forWorkflow(W), { ...draft, selectedWorkflow: "" }), false);
    // Older servers don't say which workflow; the checkpoint still has to match.
    const legacy = forWorkflow(W);
    delete legacy.templates.picked;
    assert.equal(configFitsDraft(legacy, draft), true);
  });
});

describe("reusing a saved result replaces the draft's options", () => {
  const T = "image_sensenova_u16_t2i";
  const editedDraft = () => ({
    ...createDefaultDraft(),
    selectedWorkflow: T,
    templateValues: { [T]: { "Turbo Mode?": true, "Int (Steps)": 9 } },
  });
  const reuse = (replay: Record<string, unknown>) => ({
    ...editedDraft(),
    ...replayTemplatePatch({ from_result: true, prompt: "Saved default prompt", ...replay }),
  });

  it("a result saved with no options (or an older file) runs on defaults", () => {
    assert.deepEqual(reuse({}).templateValues, {});
    assert.equal(reuse({}).selectedWorkflow, "");
    assert.deepEqual(reuse({ comfy_template_options: {} }).templateValues, {});
    assert.deepEqual(reuse({ comfy_template_options: { [T]: {} } }).templateValues, {});
  });

  it("an explicit workflow and partial options replace, never merge", () => {
    const next = reuse({
      comfy_template: T,
      comfy_template_options: { [T]: { "Int (Setps)": 30 } },
    });
    assert.equal(next.selectedWorkflow, T);
    assert.deepEqual(next.templateValues, { [T]: { "Int (Setps)": 30 } });
  });

  it("explicit false and zero are kept", () => {
    const next = reuse({ comfy_template_options: { [T]: { "Turbo Mode?": false, seed: 0 } } });
    assert.deepEqual(next.templateValues, { [T]: { "Turbo Mode?": false, seed: 0 } });
  });

  it("a second reuse into an edited draft replaces again", () => {
    const first = reuse({ comfy_template_options: { [T]: { "Int (Setps)": 30 } } });
    const second = {
      ...first,
      ...replayTemplatePatch({ from_result: true, comfy_template_options: {} }),
    };
    assert.deepEqual(second.templateValues, {});
  });

  it("audio.cpp model and adapter settings are replaced the same way", () => {
    const draft = {
      ...createDefaultDraft(),
      templateValues: { "audiocpp:model": { lora_scale: 0.7 }, "audiocpp:request": { speed: 1.4 } },
    };
    const next = {
      ...draft,
      ...replayTemplatePatch({
        from_result: true,
        comfy_template_options: { "audiocpp:request": { speed: 1 } },
      }),
    };
    assert.deepEqual(next.templateValues, { "audiocpp:request": { speed: 1 } });
  });

  it("a plain model pick only sets what it names", () => {
    assert.deepEqual(replayTemplatePatch({ base_model_name: "x", comfy_template: T }), {
      selectedWorkflow: T,
    });
    assert.deepEqual(replayTemplatePatch({ base_model_name: "x" }), {});
  });
});

describe("a full sequence of edits sends the right job", () => {
  const T2I = "image_sensenova_u16_t2i";
  const EDIT = "image_sensenova_u16_image_edit";
  const opt = (template: string, name: string, kind: string, value: unknown, extra = {}) => ({
    name,
    label: name,
    kind,
    default: value,
    info: null,
    advanced: false,
    min: null,
    max: null,
    step: null,
    choices: [],
    multiline: false,
    targets: [{ template, key: name }],
    modes: [],
    ...extra,
  });
  const configFor = (picked: string) => {
    const config = makeBaseConfig();
    config.templates.picked = picked;
    config.templates.workflows = [
      { value: T2I, label: "Text to image" },
      { value: EDIT, label: "Edit" },
    ] as ChoiceOption[];
    const template = picked || T2I;
    config.templates.options = [
      opt(template, "Turbo Mode?", "BOOLEAN", false),
      opt(template, "Int (Steps)", "INT", 8, {
        requires: [{ template, key: "Turbo Mode?", value: true }],
      }),
    ] as typeof config.templates.options;
    return config;
  };
  const send = (draft: ReturnType<typeof createDefaultDraft>, config: ModelConfigPayload) =>
    buildGenerationPayload(
      draft,
      deriveCapabilities(config, "images", "comfyui", config.checkpoint),
      config,
    );

  it("pre-filled draft, Gallery reuse, sampling update, then a workflow change", () => {
    let config = configFor(T2I);
    // A draft restored from the session with Turbo and 9 steps on the text workflow.
    let draft: WorkspaceDraft = {
      ...createDefaultDraft(),
      checkpoint: config.checkpoint,
      prompt: "edited",
      selectedWorkflow: T2I,
      templateValues: { [T2I]: { "Turbo Mode?": true, "Int (Steps)": 9 } },
    };
    draft = reconcileDraftOnModelChange(draft, config).draft;
    assert.deepEqual(send(draft, config).comfy_template_options, {
      [T2I]: { "Turbo Mode?": true, "Int (Steps)": 9 },
    });

    // Reuse a result made on defaults with the same checkpoint.
    draft = {
      ...draft,
      prompt: "Saved default prompt",
      ...replayTemplatePatch({ from_result: true, comfy_template: T2I }),
    };
    draft = reconcileDraftOnModelChange(draft, config).draft;
    assert.deepEqual(send(draft, config).comfy_template_options, {});
    assert.equal(send(draft, config).prompt, "Saved default prompt");

    // Turn Turbo on again, then edit CFG: the response is for the same workflow.
    draft = { ...draft, templateValues: { [T2I]: { "Turbo Mode?": true } } };
    const afterCfg = configFor(T2I);
    afterCfg.sampling.rows = afterCfg.sampling.rows.map((row) =>
      row.key === "cfg" ? { ...row, value: 4.5 } : row,
    );
    assert.equal(configFitsDraft(afterCfg, draft), true);
    draft = reconcileDraftOnModelChange(draft, afterCfg).draft;
    config = afterCfg;
    const job = send(draft, config);
    assert.equal(job.cfg, 4.5);
    assert.equal(job.comfy_template, T2I);
    assert.deepEqual(job.comfy_template_options, { [T2I]: { "Turbo Mode?": true } });

    // Pick the edit workflow: the old workflow's values are not sent to it.
    draft = { ...draft, selectedWorkflow: EDIT };
    assert.equal(configFitsDraft(config, draft), false);
    config = configFor(EDIT);
    draft = reconcileDraftOnModelChange(draft, config).draft;
    const edited = send(draft, config);
    assert.equal(edited.comfy_template, EDIT);
    assert.deepEqual(edited.comfy_template_options, {});
  });
});

describe("nested choices in a workflow's options", () => {
  const T = "utility_sam3d_body";
  const opt = (
    name: string,
    kind: TemplateOptionItem["kind"],
    value: unknown,
    extra: Partial<TemplateOptionItem> = {},
  ): TemplateOptionItem => ({
    name,
    label: name,
    kind,
    default: value,
    info: null,
    advanced: true,
    min: null,
    max: null,
    step: null,
    choices: [],
    multiline: false,
    targets: [{ template: T, key: name }],
    modes: [],
    ...extra,
  });
  const options = [
    opt("127.format", "COMBO", "glb", { choices: ["glb", "bvh"] }),
    opt("127.format.mesh_style", "COMBO", "scail", {
      choices: ["body_mesh", "openpose", "scail"],
      requires_all: [{ template: T, key: "127.format", value: "glb" }],
    }),
    opt("127.format.mesh_style.stick_radius_m", "FLOAT", 0.022, {
      requires_all: [{ template: T, key: "127.format", value: "glb" }],
      requires: [
        { template: T, key: "127.format.mesh_style", value: "openpose" },
        { template: T, key: "127.format.mesh_style", value: "scail" },
      ],
    }),
  ];
  const active = (values: Record<string, unknown>) => {
    const read = effectiveReader(options, (_t, key) => values[key]);
    return options.filter((o) => isOptionActive(o, read)).map((o) => o.name);
  };

  it("an input two styles share shows under either, only inside its outer choice", () => {
    assert.ok(active({}).includes("127.format.mesh_style.stick_radius_m"));
    assert.ok(
      active({ "127.format.mesh_style": "openpose" }).includes(
        "127.format.mesh_style.stick_radius_m",
      ),
    );
    assert.ok(
      !active({ "127.format.mesh_style": "body_mesh" }).includes(
        "127.format.mesh_style.stick_radius_m",
      ),
    );
    assert.deepEqual(active({ "127.format": "bvh" }), ["127.format"]);
  });
});

describe("an input several choices bring uses the picked choice's limits", () => {
  const T = "utility_sam3d_body";
  const style = {
    name: "127.format.mesh_style",
    label: "Mesh style",
    kind: "COMBO" as const,
    default: "scail",
    info: null,
    advanced: true,
    min: null,
    max: null,
    step: null,
    choices: ["openpose", "scail"],
    multiline: false,
    targets: [{ template: T, key: "127.format.mesh_style" }],
    modes: [],
  };
  const radius = {
    ...style,
    name: "127.format.mesh_style.stick_radius_m",
    label: "Stick radius m",
    kind: "FLOAT" as const,
    default: 0.022,
    min: 0.002,
    max: 0.1,
    choices: [],
    targets: [{ template: T, key: "127.format.mesh_style.stick_radius_m" }],
    variants: [
      {
        when: [{ template: T, key: "127.format.mesh_style", value: "openpose" }],
        max: 0.05,
        default: 0.008,
      },
      {
        when: [{ template: T, key: "127.format.mesh_style", value: "scail" }],
        max: 0.1,
        default: 0.022,
      },
    ],
  };
  const options = [style, radius];
  const at = (values: Record<string, unknown>) => {
    const read = effectiveReader(options, (_t, key) => values[key]);
    return { read, shown: shownOptions(options, read)[1] };
  };

  it("OpenPose shows its own maximum and default; SCAIL its own", () => {
    const openpose = at({ "127.format.mesh_style": "openpose" });
    assert.equal(openpose.shown.max, 0.05);
    assert.equal(openpose.read(T, "127.format.mesh_style.stick_radius_m"), 0.008);
    assert.ok(optionProblem(openpose.shown, 0.08));
    const scail = at({});
    assert.equal(scail.shown.max, 0.1);
    assert.equal(optionProblem(scail.shown, 0.08), null);
    // Back to OpenPose: its limits apply again; an explicit value is kept.
    const back = at({
      "127.format.mesh_style": "openpose",
      "127.format.mesh_style.stick_radius_m": 0,
    });
    assert.equal(back.read(T, "127.format.mesh_style.stick_radius_m"), 0);
  });

  it("the resolved option keeps everything else", () => {
    const read = effectiveReader(options, () => undefined);
    const resolved = resolveVariant(radius, read);
    assert.equal(resolved.name, radius.name);
    assert.deepEqual(resolved.targets, radius.targets);
  });
});
