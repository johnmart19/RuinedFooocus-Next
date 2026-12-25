from ruinedfooocus.core.paths import data_path
import sys
from ruinedfooocus.core.config_io import load_json, save_json, try_save_json
from ruinedfooocus.core.remembered import remembered

MODEL_DEFAULT_SELECTIONS = ("Model Defaults", "Model settings", "Model defaults")


class UnavailableModelRecipe(ValueError):
    """The model can load, but Auto cannot select a supported sampling recipe."""


@remembered("samplers")
def _sampling_names():
    from comfy.samplers import KSampler

    return [list(KSampler.SAMPLERS), list(KSampler.SCHEDULERS)]


class PerformanceSettings:
    PERFORMANCE_FILE = data_path("settings", "performance.json")
    CUSTOM_PERFORMANCE = "Own settings"
    MODEL_PERFORMANCE = MODEL_DEFAULT_SELECTIONS[0]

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
        # Sampling defaults come from each model's ComfyUI workflow ("Model defaults");
        # this file only keeps the user's own saved presets.
        default_data = {}
        data = self._load_data(self.PERFORMANCE_FILE)

        # Retain old recipes for saved selections, but keep them out of the menu.
        self.legacy_options = {
            name: value
            for name, value in data.items()
            if name in self.RETIRED_PRESETS
            or (value.get("video_models") and not value.get("image_models"))
        }
        current = {name: value for name, value in data.items() if name not in self.legacy_options}
        options = {
            name: defaults | current.get(name, {}) for name, defaults in default_data.items()
        }
        for name, defaults in default_data.items():
            options[name]["recommended_resolutions"] = defaults.get("recommended_resolutions", "")
        options.update({name: value for name, value in current.items() if name not in options})
        if data != (kept := self.legacy_options | options):
            try_save_json(self.PERFORMANCE_FILE, kept)
        return options

    def _load_data(self, file_path):
        if not file_path.exists():
            try_save_json(file_path, {})
        return load_json(file_path, {})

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
        samplers, schedulers = _sampling_names()  # Kept for the next start.
        if current is not None:
            samplers, schedulers = current.SAMPLERS, current.SCHEDULERS
        return tuple(samplers), tuple(schedulers)

    def named(self, name):
        """``name`` as a job can use it. A retired preset that is no longer stored gives
        the model's own defaults; None for a name RF does not know: 30 steps at CFG 8
        turned a turbo model's picture into a blur without a word."""
        if name in (*MODEL_DEFAULT_SELECTIONS, self.CUSTOM_PERFORMANCE, "Custom..."):
            return name
        if name in self.performance_options or name in self.legacy_options:
            return name
        return self.MODEL_PERFORMANCE if name in self.RETIRED_PRESETS else None

    def saved_for(self, defaults, model):
        """The profile's saved performance for ``model``. Own settings (steps, guidance,
        sampler) were set for one model; another model gets its own defaults instead:
        30 steps saved while using SDXL turned a turbo model's picture into noise, and a
        reused Anima setup made every FLUX.2 Klein edit run 30 steps instead of 4."""
        selected = defaults.get("performance", self.MODEL_PERFORMANCE)

        def name(value):
            return str(value or "").replace("\\", "/").casefold()

        if selected == self.CUSTOM_PERFORMANCE and name(defaults.get("performance_model")) != name(
            model
        ):
            return self.MODEL_PERFORMANCE
        return selected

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

    def choices_for_model(self, model_base, checkpoint=None):
        return [self.MODEL_PERFORMANCE, self.CUSTOM_PERFORMANCE]

    def selection_for_model(self, family, checkpoint, current):
        return (
            self.CUSTOM_PERFORMANCE
            if current in (self.CUSTOM_PERFORMANCE, "Custom...")
            else self.MODEL_PERFORMANCE
        )
