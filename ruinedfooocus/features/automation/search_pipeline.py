import datetime
import glob
import json
from pathlib import Path
import re

from PIL import Image

# Copy this file, add suitable code and add logic to ruinedfooocus/features/generation/pipelines.py to select it


def search_for_words(searchfor, prompt):
    searchfor = searchfor.lower()
    prompt = prompt.lower()
    words = searchfor.split(",")
    result = True
    for word in words:
        word = word.strip()
        if word not in prompt:
            result = False
            break
    return result


def _saved_prompt(file):
    try:
        with Image.open(file) as image:
            parameters = image.info.get("parameters")
    except (OSError, ValueError, Image.DecompressionBombError):
        return ""
    if not isinstance(parameters, str) or not parameters:
        return ""
    try:
        metadata = json.loads(parameters)
    except ValueError:
        # Imported PNGs can store the prompt followed by a settings block.
        return re.split(r"\r?\n(?:Negative prompt:|Steps:)", parameters, maxsplit=1)[0]
    if isinstance(metadata, dict):
        prompt = metadata.get("Prompt", metadata.get("prompt"))
        if isinstance(prompt, str):
            return prompt
    return ""


def search(search_string, maxresults=10, callback=None):
    from ruinedfooocus.app import state as shared

    images = []
    skip = 0

    folder = shared.path_manager.model_paths["temp_outputs_path"]
    current_time = datetime.datetime.now()
    daystr = current_time.strftime("%Y-%m-%d")

    # Parse search arguments
    searchfor = re.sub(r"search: *", "", search_string, count=1, flags=re.IGNORECASE)

    chomp = True  # Do this until we can't chomp off any more options
    while chomp:
        chomp = False

        # Date
        matchstr = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}\s?"
        match = re.match(matchstr, searchfor, re.IGNORECASE)
        if match is not None:
            daystr = match.group().strip()
            searchfor = re.sub(matchstr, "", searchfor)
            chomp = True

        # All Dates
        matchstr = r"^all:\s?"
        match = re.match(matchstr, searchfor, re.IGNORECASE)
        if match is not None:
            daystr = "*"
            searchfor = re.sub(matchstr, "", searchfor)
            chomp = True

        # Skip
        matchstr = r"^skip:\s?(?P<skip>[0-9]+)\s?"
        match = re.match(matchstr, searchfor, re.IGNORECASE)
        if match is not None:
            skip = int(match.group("skip"))
            searchfor = re.sub(matchstr, "", searchfor)
            chomp = True

        # Skip more
        matchstr = r"^\+(?P<skip>[0-9]+)\s?"
        match = re.match(matchstr, searchfor, re.IGNORECASE)
        if match is not None:
            skip += int(match.group("skip"))
            searchfor = re.sub(matchstr, "", searchfor)
            chomp = True

        # Set max
        matchstr = r"^max:\s?(?P<max>[0-9]+)\s?"
        match = re.match(matchstr, searchfor, re.IGNORECASE)
        if match is not None:
            maxresults = int(match.group("max"))
            searchfor = re.sub(matchstr, "", searchfor)
            chomp = True

    searchfor = searchfor.strip()
    if maxresults <= 0:
        return []

    # For all folder/daystr/*.(png|gif) ... match metadata
    globs = ["*.png", "*.gif"]
    pngs = set()
    for g in globs:
        for f in glob.glob(str(Path(folder) / daystr / g)):
            pngs.add(f)
    pngs = sorted(pngs)

    found = 0
    for file in pngs:
        prompt = _saved_prompt(file) if searchfor else ""
        if not searchfor or (prompt and search_for_words(searchfor, prompt)):
            # Return finished image to preview
            if callback is not None and found > skip:
                callback(found - skip, 0, 0, maxresults, None)  # Returning im here is a bit much...
            images.append(file)
            found += 1
        if found >= (maxresults + skip):
            break

    return images[skip:]


class pipeline:
    pipeline_type = ["search"]

    model_hash = ""

    def parse_gen_data(self, gen_data):
        gen_data["original_image_number"] = gen_data["image_number"]
        gen_data["image_number"] = 1
        gen_data["show_preview"] = False
        return gen_data

    def load_base_model(self, name, hash=None):
        # We're not doing models here
        return

    def load_loras(self, loras):
        return

    def process(
        self,
        gen_data=None,
        callback=None,
    ):
        from ruinedfooocus.app import async_worker as worker

        worker.add_result(gen_data["task_id"], "preview", (-1, "Searching ...", None))
        maxresults = gen_data["original_image_number"]
        maxresults = 100 if maxresults <= 1 else maxresults  # 0 and 1 is 100 matches (max)

        images = search(gen_data["positive_prompt"], maxresults=maxresults, callback=callback)

        return images
