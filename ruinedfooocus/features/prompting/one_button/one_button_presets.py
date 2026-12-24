from ruinedfooocus.core.paths import data_path
import json
from pathlib import Path
from ruinedfooocus.core.config_io import load_json, save_json
from .data_store import user_file


class OneButtonPresets:
    DEFAULT_OBP_FILE = Path(__file__).with_name("presets") / "obp_presets.default"
    OBP_FILE = None  # Resolve the active RF_DATA_DIR at instance creation.
    CUSTOM_OBP = "Custom..."
    RANDOM_PRESET_OBP = "All (random)..."
    # Renamed bundled presets; saved files and settings keep working.
    RENAMED = {"WIERD HATS": "Weird Hats"}

    def __init__(self):
        self.OBP_FILE = self.OBP_FILE or data_path("random_prompt", "userfiles", "obp_presets.json")
        self.opb_presets = self.load_obp_presets()

    def load_obp_presets(self):
        try:
            default_data = self._load_data(self.DEFAULT_OBP_FILE)
        except (OSError, ValueError):
            print(f"ERROR: Failed to load {self.DEFAULT_OBP_FILE}")
            default_data = {}
        source = self.OBP_FILE if self.OBP_FILE.exists() else user_file("obp_presets.json")
        self.read_error = None
        try:
            # A damaged file is kept beside the original, so a later save loses nothing.
            data = load_json(source, {}) if source else {}
        except OSError as error:  # Locked or not permitted: the bundled presets still work.
            print(f"ERROR: Failed to load {source}: {error}")
            self.read_error, data = error, {}
        # An entry that is no preset is not used, but it stays in the file.
        self.unusable = {name: value for name, value in data.items() if not isinstance(value, dict)}
        for name in self.unusable:
            print(f"One Button preset {name!r} in {source} is not usable.")
            del data[name]

        for old, new in self.RENAMED.items():
            if old in data and new not in data:
                data[new] = data.pop(old)

        for name, settings in default_data.items():
            if name not in data:
                data[name] = settings
            elif "enhancement_focus" in settings:
                data[name].setdefault("enhancement_focus", settings["enhancement_focus"])

        # Sanity check
        for name, settings in data.items():
            if settings.get("subject") == "------ all":
                settings["subject"] = "all"
            # Upgrade unchanged bundled anime text, preserving custom preset edits.
            if name in ("Waifu's", "Husbando's"):
                bundled = default_data.get(name, {})
                for key, old in {
                    "prefixprompt": "(((masterpiece))), (((best quality))), anime style, 2d,",
                    "suffixprompt": "key visual",
                }.items():
                    if settings.get(key) == old and key in bundled:
                        settings[key] = bundled[key]

        return data

    def _load_data(self, file_path):
        with open(file_path, encoding="utf-8-sig") as file:
            data = json.load(file)
        if not isinstance(data, dict) or any(
            not isinstance(value, dict) for value in data.values()
        ):
            raise ValueError(f"{file_path}: presets must map names to settings objects")
        return data

    def _save(self):
        """Write only what differs from the bundled presets: those follow the app."""
        if self.read_error is not None:
            raise self.read_error  # Its presets are not known here: writing would lose them.
        bundled = self._bundled()
        own = {
            name: value for name, value in self.opb_presets.items() if value != bundled.get(name)
        }
        save_json(self.OBP_FILE, self.unusable | own)

    def _bundled(self):
        try:
            return self._load_data(self.DEFAULT_OBP_FILE)
        except (OSError, ValueError):
            return {}

    def own_names(self):
        """Presets the user made: they can be deleted, the bundled ones come back."""
        bundled = self._bundled()
        return [name for name in self.opb_presets if name not in bundled]

    def save(self, name, values):
        name = " ".join(str(name).split())
        if not name or len(name) > 60 or "/" in name:
            raise ValueError("Give the preset a name of up to 60 characters, without a slash.")
        if name in self._bundled() or name in (self.CUSTOM_OBP, self.RANDOM_PRESET_OBP):
            raise ValueError("A built-in preset has this name. Choose another one.")
        self.opb_presets[name] = dict(values)
        self.unusable.pop(name, None)
        self._save()

    def delete(self, name):
        if name not in self.own_names():
            return False
        del self.opb_presets[name]
        self._save()
        return True

    def resolve_name(self, name):
        # If both names were customized, a saved selection must keep its own values.
        return name if name in self.opb_presets else self.RENAMED.get(name, name)

    def get_obp_preset(self, name):
        name = self.resolve_name(name)
        # Saved settings or API calls may name a deleted/renamed preset; fall back to Standard.
        if name in self.opb_presets:
            return self.opb_presets[name]
        if name not in ("", self.CUSTOM_OBP, self.RANDOM_PRESET_OBP):
            print(f"One Button preset {name!r} not found, using Standard.")
        return self.opb_presets.get("Standard") or next(iter(self.opb_presets.values()), {})
