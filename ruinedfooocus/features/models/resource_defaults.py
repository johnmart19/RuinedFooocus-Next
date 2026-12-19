"""Automatic component filenames for the legacy image slots (no GPU imports).

One entry per slot that `image_components.IMAGE_COMPONENTS` or a utility names;
ComfyUI templates name their own encoders and VAEs.
"""

RESOURCE_DEFAULTS = {
    "clip_bernini_umt5": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "vae_bernini": "Wan2_1_VAE_bf16.safetensors",
    "clip_qwen35_9b": "qwen3.5_9b_int8_convrot.safetensors",
    "clip_g": "clip_g.safetensors",
    "clip_gemma": "gemma_2_2b_fp16.safetensors",
    "clip_gemma2_it_elm": "gemma_2_2b_it_elm_fp8_scaled.safetensors",
    "clip_gemma3": "gemma_3_4b_it_bf16.safetensors",
    "clip_jina": "jina_clip_v2_bf16.safetensors",
    "clip_joyimage_8b": "qwen3vl_8b_joyimage_edit_int8_convrot.safetensors",
    "clip_l": "clip_l.safetensors",
    "clip_sd4x_h": "sd4x_clip_h.safetensors",
    "clip_llama": "llama_q2.gguf",
    "clip_lens_gpt_oss": "gpt_oss_20b_nvfp4.safetensors",
    "clip_ming_image": "ming_image_0.1_ling_mini_2.0_int8_convrot.safetensors",
    "clip_qwen_image21": "qwen3vl_8b_int8_convrot.safetensors",
    "clip_ministral3": "ministral-3-3b.safetensors",
    "clip_mistral3": "mistral_3_small_flux2_fp8.safetensors",
    "clip_omnigen2_3b": "qwen_2.5_vl_fp16.safetensors",
    "clip_qwen25": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
    "clip_qwen3_06b": "qwen_3_06b_base.safetensors",
    "clip_qwen3_4b": "Qwen3-4B-Q4_K_M.gguf",
    "clip_qwen3_8b": "Qwen3-8B-Q8_0.gguf",
    "clip_minimax_h3_image": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    "vae_minimax_h3_image": "minimax_h3_image_vae_fp16.safetensors",
    "clip_qwen3vl_4b": "qwen3vl_4b_bf16.safetensors",
    "clip_qwen3vl_4b_scaled": "qwen3vl_4b_fp8_scaled.safetensors",
    "clip_qwen3vl_8b": "qwen3vl_8b_fp8_scaled.safetensors",
    "clip_qwen3vl_8b_scaled": "qwen3vl_8b_fp8_scaled.safetensors",
    "clip_t5": "t5-v1_1-xxl-encoder-Q3_K_S.gguf",
    "vae_flux": "ae.safetensors",
    "vae_flux2": "flux2-vae.safetensors",
    "vae_lumina2": "lumina2_vae_fp32.safetensors",
    "vae_mage_flow": "mage_flow_vae_bf16.safetensors",
    "vae_ming_image": "ming_image_vae_bf16.safetensors",
    "vae_qwen_image21": "qwen_image_2.1_vae_bf16.safetensors",
    "vae_qwen_image": "qwen_image_vae.safetensors",
    "vae_sd": "sd15_vae.safetensors",
    "vae_sd4x": "sd4x_vae.safetensors",
    "vae_sd3": "sd3_vae.safetensors",
    "vae_sdxl": "sdxl_vae.safetensors",
    "vae_wan": "wan_2.1_vae.safetensors",
}


def resource_name(key, values):
    return values.get(key) or RESOURCE_DEFAULTS.get(key)
