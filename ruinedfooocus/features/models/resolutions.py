from ruinedfooocus.core.paths import data_path, resource_path
import json
from pathlib import Path
from threading import RLock

from ruinedfooocus.core.config_io import load_json, save_json


class ResolutionSettings:
    DEFAULT_RESOLUTIONS_FILE = resource_path("defaults", "resolutions.default")
    RESOLUTIONS_FILE = data_path("settings", "resolutions.json")
    CUSTOM_RESOLUTION = "Custom..."

    def __init__(self):
        self.profile = None
        self._custom_lock = RLock()
        self.load_resolutions()

    def _custom_file(self):
        from ruinedfooocus.core.profile_store import profile_folder

        return profile_folder(self.profile) / "image_sizes.json"

    def _custom_entries(self):
        path = self._custom_file()
        if not path.is_file():
            return []
        if path.stat().st_size > 256 * 1024:
            raise ValueError(
                "Saved image sizes exceed the supported file size. Your file was preserved."
            )
        value = load_json(path, {})
        if not path.is_file():  # Damaged (a power cut): kept beside it, a new list begins.
            return []
        if (
            not isinstance(value, dict)
            or type(value.get("schema_version")) is not int
            or value["schema_version"] != 1
            or not isinstance(value.get("sizes"), list)
        ):
            raise ValueError("Unsupported saved image sizes. Your existing file was preserved.")
        from ruinedfooocus.features.generation.size_plan import dimension

        for entry in value["sizes"]:
            if not isinstance(entry, dict) or any(
                not isinstance(entry.get(key), str) or not entry[key].strip()
                for key in ("name", "family")
            ):
                raise ValueError("Invalid saved image size. Your existing file was preserved.")
            dimension(entry.get("width"))
            dimension(entry.get("height"))
        return value["sizes"]

    def save_custom(self, name, width, height, family):
        """Keep a named size for a model family; returns its entry in the size list."""
        from ruinedfooocus.features.generation.size_plan import dimension
        from ruinedfooocus.features.models.image_scope import require_image_family

        require_image_family(family)
        width, height = dimension(width), dimension(height)
        if min(width, height) < 64:
            raise ValueError("Choose a width and height of at least 64 pixels.")
        name = str(name).strip()
        if not name or len(name) > 80 or name in self.builtin_names:
            raise ValueError("Choose a name of 1–80 characters that differs from built-in sizes.")
        with self._custom_lock:
            entries = [
                item
                for item in self._custom_entries()
                if (item["name"], item["family"]) != (name, family)
            ]
            entries.append(dict(name=name, family=family, width=width, height=height))
            save_json(self._custom_file(), dict(schema_version=1, sizes=entries))
            self.load_resolutions()
        return f"{width}x{height} ({name} · {family})"

    def saved_sizes(self):
        """The entries of the size list the user saved, which remove_custom takes."""
        return [
            f"{w}x{h} ({name})"
            for name, (w, h) in self.base_ratios.items()
            if name in self.profile_custom
        ]

    def remove_custom(self, selection):
        with self._custom_lock:
            saved = next(
                (
                    self.profile_custom[name]
                    for name, (w, h) in self.base_ratios.items()
                    if name in self.profile_custom and f"{w}x{h} ({name})" == selection
                ),
                None,
            )
            if saved is None:
                raise ValueError("Only sizes you saved can be removed.")
            entries = [
                item for item in self._custom_entries() if (item["name"], item["family"]) != saved
            ]
            save_json(self._custom_file(), dict(schema_version=1, sizes=entries))
            self.load_resolutions()

    def load_resolutions(self):
        self.base_ratios = {}

        data = load_json(self.RESOLUTIONS_FILE, {})
        # Ignore obsolete recipes while preserving the original saved entries.
        self._obsolete_resolutions = {
            key: value
            for key, value in data.items()
            if value.get("video_models") and not value.get("image_models")
        }
        data = {key: value for key, value in data.items() if key not in self._obsolete_resolutions}

        # Append new defaults without replacing the user's saved resolutions.
        with self.DEFAULT_RESOLUTIONS_FILE.open() as f:
            for ratio, res in json.load(f).items():
                data.setdefault(ratio, res)

        self.profile_custom = {}
        try:
            entries = self._custom_entries()
        except (OSError, ValueError) as error:
            print(f"Saved custom sizes could not be read: {error}")
            entries = []
        from ruinedfooocus.features.models.image_scope import retired_family

        for entry in entries:
            if retired_family(entry["family"]):
                continue
            name = f"{entry['name']} · {entry['family']}"
            data[name] = dict(
                width=entry["width"], height=entry["height"], image_models=[entry["family"]]
            )
            self.profile_custom[name] = (entry["name"], entry["family"])
        self.image_models = {name: res.get("image_models", []) for name, res in data.items()}
        with self.DEFAULT_RESOLUTIONS_FILE.open() as f:
            self.builtin_names = set(json.load(f))

        # Square, landscape, portrait; then ratio and pixel area within each group.
        def order(item):
            name, res = item
            width, height = res["width"], res["height"]
            return (
                0 if width == height else 1 if width > height else 2,
                max(width, height) / min(width, height),
                width * height,
                name.casefold(),
            )

        for ratio, res in sorted(data.items(), key=order):
            self.base_ratios[ratio] = (res["width"], res["height"])

        self.aspect_ratios = {f"{v[0]}x{v[1]} ({k})": v for k, v in self.base_ratios.items()}
        self.aspect_ratios.update(
            {f"{width}x{height}": (width, height) for width, height in self.base_ratios.values()}
        )

        return self.base_ratios

    def choices_for_model(self, family, checkpoint=None, performance=None, workflow=""):
        from ruinedfooocus.features.models.image_scope import require_image_family

        require_image_family(family)
        choices = [
            f"{width}x{height} ({name})"
            for name, (width, height) in self.base_ratios.items()
            if (
                (not self.image_models[name] or family in self.image_models[name])
                and self.is_custom(f"{width}x{height} ({name})")
            )
        ]
        recommended, _source, recipe = self._recommendation(
            family, checkpoint, performance, workflow
        )
        publisher = set(recipe.get("publisher", ()))
        from ruinedfooocus.features.models.native_resolutions import aspect_ratio_label

        for width, height in recommended:
            self.aspect_ratios[f"{width}x{height}"] = (width, height)
            if not any(self.aspect_ratios[value] == (width, height) for value in choices):
                ratio = aspect_ratio_label(width, height)
                label = (
                    f"{width}x{height} ({family} recommended)"
                    if (width, height) in publisher
                    else f"{width}x{height} ({ratio} · ComfyUI preset)"
                    if ratio
                    else f"{width}x{height} (ComfyUI preset)"
                )
                self.aspect_ratios[label] = (width, height)
                choices.append(label)
        choices.sort(key=lambda value: self.aspect_ratios[value] not in recommended)
        return choices + [self.CUSTOM_RESOLUTION]

    def recommendation(self, family, checkpoint=None, performance=None, workflow=""):
        sizes, source, _ = self._recommendation(family, checkpoint, performance, workflow)
        return sizes, source

    def _recommendation(self, family, checkpoint=None, performance=None, workflow=""):
        """The model's sizes from ComfyUI: its template's canvas, the other aspect
        ratios ComfyUI's ResolutionSelector gives at that pixel budget, then any sizes
        the model's publisher lists. A model without a template gets the 1 MP grid."""
        from ruinedfooocus.features.generation.comfy_templates import template_size
        from ruinedfooocus.features.models.native_resolutions import aspect_presets

        found = template_size(checkpoint, workflow) if checkpoint else None
        if found is not None:
            template, size, step = found
            source = f"ComfyUI template {template}"
        else:
            size, step, source = (1024, 1024), 64, "ComfyUI aspect presets"
        ordered = [tuple(size)]
        for other in aspect_presets(*size, step):
            if tuple(other) not in ordered:
                ordered.append(tuple(other))
        publisher = [s for s in self._publisher_sizes(checkpoint, performance) if s not in ordered]
        recipe = {
            "provenance": {"kind": "native_workflow", "label": source},
            "publisher": publisher,
        }
        return ordered + publisher, source, recipe

    def _publisher_sizes(self, checkpoint, performance):
        """Sizes the model's own page lists (Civitai or Hugging Face), if cached."""
        recommendations = getattr(performance, "model_recommendations", None)
        if recommendations is None or not checkpoint:
            return []
        sizes, source = recommendations.cached_resolutions(checkpoint)
        if source is None:
            from ruinedfooocus.features.models.model_recommendations import published_resolutions

            metadata = recommendations.metadata(checkpoint)
            if self._current_metadata(checkpoint, metadata):
                sizes = published_resolutions(metadata)
        return [tuple(size) for size in sizes or ()]

    @staticmethod
    def _current_metadata(checkpoint, metadata):
        from ruinedfooocus.features.models.model_identity import file_signature
        import sys

        try:
            selected = Path(checkpoint)
            if not selected.is_absolute():
                models = getattr(sys.modules.get("ruinedfooocus.app.state"), "models", None)
                selected = (
                    models.get_file("checkpoints", checkpoint) if models is not None else None
                )
            return selected is not None and file_signature(selected) == metadata.get(
                "_rf_file_signature"
            )
        except (OSError, ValueError, TypeError):
            return False

    def recommended_sizes(self, family, checkpoint=None, performance=None, workflow=""):
        return self.recommendation(family, checkpoint, performance, workflow)[0]

    def model_selection(
        self,
        family,
        current,
        automatic,
        checkpoint=None,
        performance=None,
        *,
        force=False,
        workflow="",
    ):
        """Follow model defaults until a deliberate size or replay takes ownership.
        ``workflow``: the one picked by hand, whose size then comes first."""
        choices = self.choices_for_model(family, checkpoint, performance, workflow)
        # Library setup replay restores dimensions through Custom, independently
        # of the previous session's automatic-size checkbox.
        automatic = automatic is True and (force or current != self.CUSTOM_RESOLUTION)
        sizes = self.recommended_sizes(family, checkpoint, performance, workflow)
        if automatic:
            current = (
                next(value for value in choices if self.aspect_ratios.get(value) == sizes[0])
                if sizes
                else choices[0]
            )
        elif current not in choices:
            if current in self.aspect_ratios:
                choices.insert(-1, current)
            else:
                import re

                numeric = re.fullmatch(r"(\d+)x(\d+)(?: \(.+\))?", str(current))
                if numeric and min(map(int, numeric.groups())) > 0:
                    self.aspect_ratios[current] = tuple(map(int, numeric.groups()))
                    choices.insert(-1, current)
                elif current == self.CUSTOM_RESOLUTION:
                    pass
                else:
                    current = choices[0]
        return choices, current, automatic

    def is_custom(self, selection):
        return any(
            f"{w}x{h} ({name})" == selection and name not in self.builtin_names
            for name, (w, h) in self.base_ratios.items()
        )

    def selection_for_model(self, family, current):
        choices = self.choices_for_model(family)
        return current if current in choices else choices[0]
