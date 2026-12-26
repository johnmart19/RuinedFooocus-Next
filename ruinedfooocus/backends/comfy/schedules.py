"""Schedulers RF adds to ComfyUI's own."""


def beta57(model_sampling, steps):
    """ComfyUI's beta curve with alpha 0.5 and beta 0.7: more of the steps at low noise,
    where textures form. The RES4LYF nodes made the name known, and shared workflows use it."""
    from comfy.samplers import beta_scheduler

    return beta_scheduler(model_sampling, steps, alpha=0.5, beta=0.7)


def ksampler():
    """ComfyUI's KSampler class, whose lists then name RF's schedulers too."""
    from comfy import samplers

    # A name an extension or a later ComfyUI brings itself stays theirs.
    if "beta57" not in samplers.SCHEDULER_HANDLERS:
        samplers.SCHEDULER_HANDLERS["beta57"] = samplers.SchedulerHandler(beta57)
    # One list serves KSampler and every node's choices.
    if "beta57" not in samplers.SCHEDULER_NAMES:
        after = samplers.SCHEDULER_NAMES.index("beta") + 1
        samplers.SCHEDULER_NAMES.insert(after, "beta57")
    return samplers.KSampler
