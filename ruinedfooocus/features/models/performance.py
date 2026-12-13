from ruinedfooocus.core.paths import data_path, resource_path
import json
import sys
from ruinedfooocus.core.config_io import save_json

MODEL_DEFAULT_SELECTIONS = ("Model Defaults", "Model settings", "Model defaults")


class UnavailableModelRecipe(ValueError):
    """The model can load, but Auto cannot select a supported sampling recipe."""


class PerformanceSettings:
    DEFAULT_PERFORMANCE_FILE = resource_path("defaults", "index.json")
    PERFORMANCE_FILE = data_path("settings", "performance.json")
    CUSTOM_PERFORMANCE = "Own settings"
    MODEL_PERFORMANCE = MODEL_DEFAULT_SELECTIONS[0]
    LEGACY_MODEL_PERFORMANCE = MODEL_DEFAULT_SELECTIONS[1]

    RETIRED_PRESETS = {
        "Speed",
        "Quality",
        "Lcm",
        "Lightning",
        "SD3",
        "Flux",
        "SDXL - Balanced",
        "Illustrious XL - Balanced",
        "Animagine XL 3.1",
        "NoobAI XL - EPS",
        "SDXL Lightning - 2 steps",
        "SDXL Lightning - 4 steps",
        "SDXL Lightning - 8 steps",
        "FLUX.1 dev - 20 steps",
        "SD3.5 Large",
        "SD3.5 Large Turbo",
    }

    default_settings = {
        "custom_steps": 30,
        "cfg": 8,
        "sampler_name": "dpmpp_2m_sde_gpu",
        "scheduler": "karras",
        "clip_skip": 1,
    }

    def __init__(self, cache_dir="cache/checkpoints", offline=False):
        from ruinedfooocus.features.models.model_recommendations import ModelRecommendations

        self.model_recommendations = ModelRecommendations(cache_dir=cache_dir, offline=offline)
        self.performance_options = self.load_performance()

    def load_performance(self):
        default_data = self._load_data(self.DEFAULT_PERFORMANCE_FILE)
        data = self._load_data(self.PERFORMANCE_FILE)

        # Retain old recipes for saved selections, but keep them out of the menu.
        self.legacy_options = {
            name: value
            for name, value in data.items()
            if name in self.RETIRED_PRESETS
            or value.get("video_models")
            and not value.get("image_models")
        }
        current = {name: value for name, value in data.items() if name not in self.legacy_options}
        options = {
            name: defaults | current.get(name, {}) for name, defaults in default_data.items()
        }
        for name, defaults in default_data.items():
            options[name]["recommended_resolutions"] = defaults.get("recommended_resolutions", "")
        options.update({name: value for name, value in current.items() if name not in options})
        self._save_data(self.PERFORMANCE_FILE, self.legacy_options | options)
        return options

    def _load_data(self, file_path):
        if file_path == self.DEFAULT_PERFORMANCE_FILE and file_path.name == "index.json":
            from ruinedfooocus.features.models.resource_defaults import performance_defaults

            return performance_defaults(file_path.parent)
        if not file_path.exists():
            save_json(file_path, self._load_data(self.DEFAULT_PERFORMANCE_FILE))
        with open(file_path, encoding="utf-8") as handle:
            return json.load(handle)

    def _save_data(self, file_path, data):
        save_json(file_path, data)

    def save_performance(self, perf_options):
        self._save_data(self.PERFORMANCE_FILE, self.legacy_options | perf_options)
        self.performance_options = self.load_performance()

    def get_perf_options(self, name, checkpoint=None, family=None):
        if name in MODEL_DEFAULT_SELECTIONS:
            # The model's ComfyUI workflow keeps its own steps, CFG, sampler and scheduler.
            return self.default_settings | {"_recipe_baseline": "ComfyUI workflow defaults"}
        # Stale/deleted names must return usable settings, never a string.
        options = self.performance_options.get(name, self.legacy_options.get(name, {}))
        return self.default_settings | options

    def control_options(self, name, checkpoint=None, family=None):
        """Keep UI controls constructible; generation still uses strict get_perf_options."""
        try:
            return self.get_perf_options(name, checkpoint, family)
        except UnavailableModelRecipe as error:
            return self.default_settings | {"_recipe_unavailable": str(error)}

    @staticmethod
    def sampling_choices(*, required=False):
        """ComfyUI's own sampler and scheduler names."""
        current = getattr(sys.modules.get("comfy.samplers"), "KSampler", None)
        if current is None:
            from comfy.samplers import KSampler as current
        return tuple(current.SAMPLERS), tuple(current.SCHEDULERS)

    def apply(self, gen_data, family=None):
        result = gen_data.copy()
        result.pop("sampling_defaults_source", None)
        name = result.get("performance_selection")
        if name and name not in (self.CUSTOM_PERFORMANCE, "Custom..."):
            options = self.get_perf_options(name, result.get("base_model_name"), family)
            result.update({key: options[key] for key in self.default_settings})
            if name in MODEL_DEFAULT_SELECTIONS:
                result["sampling_defaults_source"] = options["_recipe_baseline"]
        return result

    def describe(self, name, locale=None):
        from ruinedfooocus.core.translation_manager import localize

        resolution = self.performance_options.get(name, {}).get("recommended_resolutions", "")
        return localize("Recommended: {sizes}", locale, sizes=resolution) if resolution else ""

    def describe_workflow(
        self, family, checkpoint, selection, steps, cfg, sampler, scheduler, locale=None
    ):
        from ruinedfooocus.core.translation_manager import localize

        if selection in MODEL_DEFAULT_SELECTIONS:
            return localize(
                "Uses the ComfyUI workflow's own steps, CFG, sampler and scheduler.", locale
            )
        values = dict(custom_steps=steps, cfg=cfg, sampler_name=sampler, scheduler=scheduler)
        if selection != self.CUSTOM_PERFORMANCE:
            values.update(self.control_options(selection, checkpoint, family))
        schedule = values["scheduler"]
        guidance = "CFG"
        text = (
            localize("Steps", locale)
            + f": {values['custom_steps']} · {guidance}: {values['cfg']}  \n"
            + localize("Sampler", locale)
            + f": {values['sampler_name']} · "
            + localize("Schedule", locale)
            + f": {schedule}\n\n"
        )
        options = self.get_perf_options(selection, checkpoint, family)
        text += (
            localize("Clip skip", locale) + f": {options['clip_skip']}"
            if selection != self.CUSTOM_PERFORMANCE
            else ""
        )
        return text

    def choices_for_model(self, model_base, checkpoint=None):
        return [self.MODEL_PERFORMANCE, self.CUSTOM_PERFORMANCE]

    def selection_for_model(self, family, checkpoint, current):
        return (
            self.CUSTOM_PERFORMANCE
            if current in (self.CUSTOM_PERFORMANCE, "Custom...")
            else self.MODEL_PERFORMANCE
        )
