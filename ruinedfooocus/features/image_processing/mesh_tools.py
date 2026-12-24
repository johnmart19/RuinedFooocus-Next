"""The Editor's mesh tools for a 3D result: their rows in 3D → Edit.

- ``mesh:face`` redraws a character's face with an image model (``mesh_face.py``).
- ``mesh:decimate``, ``mesh:unwrap`` and ``mesh:render`` are queued jobs on
  ComfyUI's mesh nodes, on the GPU (``features/generation/mesh_tools_pipeline``);
  Sculta on the CPU is their fallback.
- ``sculta:inspect`` and ``sculta:export`` (STEP, 3MF...) are Sculta only: file
  conversions that take milliseconds, answered by ``/api/v1/sculta/run``.
"""

from ruinedfooocus.core.translation_manager import localize

SCULTA_PREFIX = "sculta:"
GROUP = "mesh_tools"


def _option(name, label, kind, default, info, **extra):
    return dict(
        name=name,
        label=label,
        kind=kind,
        default=default,
        info=info,
        advanced=extra.pop("advanced", False),
        required=False,
        min=extra.pop("min", None),
        max=extra.pop("max", None),
        step=extra.pop("step", None),
        choices=extra.pop("choices", []),
        multiline=False,
        **extra,
    )


def _rows(locale):
    from ruinedfooocus.backends.sculta import runner
    from ruinedfooocus.features.generation import mesh_face, mesh_tools_pipeline as gpu

    units = {
        "mm": localize("Millimetres", locale),
        "cm": localize("Centimetres", locale),
        "m": localize("Metres", locale),
        "in": localize("Inches", locale),
    }
    views = {
        "quad": localize("Four views", locale),
        "front": localize("Front", locale),
        "right": localize("Right", locale),
        "back": localize("Back", locale),
        "left": localize("Left", locale),
        "top": localize("Top", locale),
        "iso": localize("Isometric", locale),
    }
    formats = {
        "step": localize("STEP (CAD)", locale),
        "3mf": localize("3MF (3D printing)", locale),
        "stl": "STL",
        "obj": "OBJ",
        "glb": "GLB",
    }
    on_gpu = localize("Runs on the GPU with ComfyUI.", locale)
    bake = _option(
        "bake",
        localize("Keep the look (bake textures)", locale),
        "BOOLEAN",
        True,
        localize(
            "Bakes colours, materials and detail from the original onto the new mesh. "
            "Off: shape only, also with Sculta on the CPU.",
            locale,
        ),
    )
    resolution = _option(
        "resolution",
        localize("Texture resolution", locale),
        "COMBO",
        "2048",
        localize("Size of the baked texture maps.", locale),
        choices=list(gpu.RESOLUTIONS),
    )
    padding = _option(
        "padding",
        localize("Island padding (pixels)", locale),
        "INT",
        2,
        localize("Space between UV islands.", locale),
        min=0,
        max=16,
        step=1,
        advanced=True,
    )
    return [
        (
            gpu.PREFIX + "decimate",
            localize("Optimize (decimate and bake)", locale),
            localize(
                "Makes a lighter, clean mesh that keeps the model's look: mends holes, "
                "reduces the triangles, lays out new UVs and bakes the original's colours, "
                "metal and roughness, surface detail (normal map) and shadowed creases "
                "(ambient occlusion) onto it.",
                locale,
            )
            + " "
            + on_gpu,
            "3d",
            [
                _option(
                    "target_triangles",
                    localize("Target triangles (0 = use %)", locale),
                    "INT",
                    0,
                    localize(
                        "Exact triangle budget for games or Blender (e.g. 15,000 for game "
                        "low-poly, 30,000 for characters, 60,000 for hero assets). "
                        "0 uses Keep triangles (%).",
                        locale,
                    ),
                    min=0,
                    max=500000,
                    step=1000,
                ),
                _option(
                    "percent",
                    localize("Keep triangles (%)", locale),
                    "INT",
                    25,
                    localize("The share of triangles the result keeps.", locale),
                    min=1,
                    max=99,
                    step=1,
                ),
                bake,
                resolution,
                _option(
                    "ground_pivot",
                    localize("Place origin at feet (ground on floor)", locale),
                    "BOOLEAN",
                    True,
                    localize(
                        "Moves the origin to the bottom centre so the model stands on the "
                        "floor in Blender, Unity, Unreal and Godot.",
                        locale,
                    ),
                ),
                _option(
                    "repair",
                    localize("Rebuild as one closed surface", locale),
                    "BOOLEAN",
                    False,
                    localize(
                        "For broken meshes (holes, overlapping or inside-out parts): "
                        "rebuilds the surface before reducing it. Needed for 3D printing; "
                        "thin parts may thicken.",
                        locale,
                    ),
                ),
                _option(
                    "height_m",
                    localize("Target height (metres)", locale),
                    "FLOAT",
                    0.0,
                    localize(
                        "Scales the model to this height in metres for Blender and game "
                        "engines (e.g. 1.65 for a character). 0 keeps the current size.",
                        locale,
                    ),
                    min=0.0,
                    max=100.0,
                    step=0.05,
                    advanced=True,
                ),
                _option(
                    "crease_angle",
                    localize("Smooth shading angle (degrees)", locale),
                    "FLOAT",
                    180.0,
                    localize(
                        "180 keeps organic models smooth so baked normal maps shade "
                        "without creases; lower values (35–60) keep sharp mechanical edges.",
                        locale,
                    ),
                    min=0.0,
                    max=180.0,
                    step=5.0,
                    advanced=True,
                ),
                padding,
            ],
        ),
        (
            gpu.PREFIX + "unwrap",
            localize("Unwrap UVs", locale),
            localize(
                "Makes a new UV layout and bakes the model's look onto it, so it can be "
                "painted or textured again.",
                locale,
            )
            + " "
            + on_gpu,
            "3d",
            [bake, resolution, padding],
        ),
        (
            gpu.PREFIX + "face",
            localize("Redraw the face", locale),
            localize(
                "Sharpens a character's face: an image model redraws the head from the front "
                "and the result is painted onto the texture. The shape stays. Describe the "
                "face and the style in the prompt.",
                locale,
            )
            + " "
            + on_gpu,
            "3d",
            [
                _option(
                    "model",
                    localize("Image model", locale),
                    "COMBO",
                    (models := mesh_face.image_models() or [""])[0],
                    localize("Choose one that draws the character's style well.", locale),
                    choices=models,
                ),
                _option(
                    "strength",
                    localize("Strength", locale),
                    "FLOAT",
                    0.45,
                    localize(
                        "Low values keep the face as it is and only sharpen it; high values "
                        "also mend broken eyes.",
                        locale,
                    ),
                    min=0.1,
                    max=0.9,
                    step=0.05,
                ),
            ],
        ),
        (
            gpu.PREFIX + "paint",
            localize("Match the picture's colours", locale),
            localize(
                "Paints the model with the colours of the picture it was made from: the front "
                "exactly, the sides and back to match.",
                locale,
            )
            + " "
            + on_gpu,
            "3d",
            [],
        ),
        (
            gpu.PREFIX + "rig",
            localize("Auto-rig humanoid (add skeleton)", locale),
            localize(
                "Adds a 19-bone humanoid skeleton and smooth skin weights so the character "
                "imports into Blender, Godot, Unity or Unreal ready to pose and animate. "
                "Best results with characters generated in an A-pose or T-pose.",
                locale,
            ),
            "3d",
            [
                _option(
                    "ground_pivot",
                    localize("Place origin at feet (ground on floor)", locale),
                    "BOOLEAN",
                    True,
                    localize(
                        "Moves the origin to the bottom centre so the model stands on the "
                        "floor in Blender, Unity, Unreal and Godot.",
                        locale,
                    ),
                ),
                _option(
                    "height_m",
                    localize("Target height (metres)", locale),
                    "FLOAT",
                    1.65,
                    localize(
                        "Scales the model to this height in metres for Blender and game "
                        "engines (e.g. 1.65 for a character). 0 keeps the current size.",
                        locale,
                    ),
                    min=0.0,
                    max=100.0,
                    step=0.05,
                ),
                _option(
                    "smooth_weights",
                    localize("Joint smoothing", locale),
                    "FLOAT",
                    12.0,
                    localize(
                        "Controls how smoothly bone weights blend across elbows, knees and "
                        "shoulders. Higher values bend softer.",
                        locale,
                    ),
                    min=0.0,
                    max=60.0,
                    step=2.0,
                    advanced=True,
                ),
            ],
        ),
        (
            gpu.PREFIX + "render",
            localize("Render studio preview", locale),
            localize("Renders a studio picture of the mesh as a PNG.", locale) + " " + on_gpu,
            "image",
            [
                _option(
                    "view",
                    localize("View", locale),
                    "COMBO",
                    "quad",
                    localize("Four views shows front, right, back and left.", locale),
                    choices=list(views),
                    choice_labels=views,
                ),
                _option(
                    "shading",
                    localize("Shading", locale),
                    "COMBO",
                    "texture",
                    localize("Texture shows its colours; clay shows the shape.", locale),
                    choices=list(gpu.SHADING),
                    choice_labels={
                        "texture": localize("Texture", locale),
                        "clay": localize("Clay", locale),
                        "normal": localize("Surface normals", locale),
                        "depth": localize("Depth map", locale),
                    },
                ),
                _option(
                    "size",
                    localize("Size (pixels)", locale),
                    "INT",
                    2048,
                    localize("Width and height of the picture.", locale),
                    min=256,
                    max=4096,
                    step=64,
                ),
            ],
        ),
        (
            SCULTA_PREFIX + "inspect",
            localize("Inspect", locale),
            localize(
                "Reports triangles, size, volume and whether the mesh is a watertight "
                "solid (needed for 3D printing and CAD).",
                locale,
            ),
            "text",
            [],
        ),
        (
            SCULTA_PREFIX + "export",
            localize("Export as STEP or 3MF", locale),
            localize(
                "Saves the mesh for CAD (STEP) or a slicer (3MF), also STL, OBJ or GLB, "
                "in real-world units.",
                locale,
            ),
            "3d",
            [
                _option(
                    "format",
                    localize("Format", locale),
                    "COMBO",
                    "step",
                    localize("STEP opens in CAD programs; 3MF in 3D-printing slicers.", locale),
                    choices=list(runner.EXPORT_FORMATS),
                    choice_labels=formats,
                ),
                _option(
                    "unit",
                    localize("Units", locale),
                    "COMBO",
                    "mm",
                    localize("The unit STEP and 3MF files declare.", locale),
                    choices=list(runner.UNITS),
                    choice_labels=units,
                ),
                _option(
                    "longest_side",
                    localize("Longest side", locale),
                    "FLOAT",
                    100.0,
                    localize(
                        "Scales the model so its longest side has this length in the "
                        "chosen units. 0 keeps the generated size.",
                        locale,
                    ),
                    min=0,
                    max=100000,
                    step=1,
                ),
            ],
        ),
    ]


def editor_rows(locale=None) -> list[dict]:
    """Rows for the Editor's 3D workflow list. The GPU tools are always offered (they
    need no install); the Sculta-only tools offer Sculta's install when missing."""
    from ruinedfooocus.backends.sculta import runner, runtime
    from ruinedfooocus.features.generation import mesh_face, mesh_tools_pipeline as gpu
    from ruinedfooocus.features.generation.template_options import with_targets

    sculta = runtime.installed() is not None
    task = localize("Mesh tools", locale)
    rows = []
    for template, title, description, makes, options in _rows(locale):
        only_sculta = template.startswith(SCULTA_PREFIX)
        if only_sculta and runtime.asset_name() is None:
            continue
        if template == gpu.PREFIX + "face" and not mesh_face.image_models():
            continue  # An image model redraws it.
        installed = sculta or not only_sculta
        rows.append(
            dict(
                template=template,
                title=f"{title} · Sculta" if only_sculta else title,
                description=description,
                tasks=[task],
                makes=makes,
                images=1 if template == gpu.PREFIX + "paint" else 0,
                videos=0,
                audios=0,
                models=1,
                source_extensions=list(
                    runner.SOURCE_SUFFIXES
                    if only_sculta
                    else gpu.source_suffixes(gpu.tool(template))
                ),
                prompt=template == gpu.PREFIX + "face",
                negative=False,
                voice_ref=False,
                installed=installed,
                missing=[] if installed else ["Sculta"],
                options=with_targets(options, GROUP),
            )
        )
    return rows
