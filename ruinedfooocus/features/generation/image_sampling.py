"""Native image sampling options; model recipes never replace explicit values."""

LCM_FIELDS = {
    "lcm_noise": "s_noise",
    "lcm_noise_end": "s_noise_end",
    "lcm_noise_clip": "noise_clip_std",
}


def lcm_options(values):
    defaults = dict(s_noise=1.0, s_noise_end=1.0, noise_clip_std=0.0)
    return {
        native: defaults[native] if values.get(key) is None else values[key]
        for key, native in LCM_FIELDS.items()
    }
