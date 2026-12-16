"""The Editor's Sculta tools for a 3D result: their rows in 3D → Process and options.

A row's template is ``sculta:<action>``; the Editor runs it through
``/api/v1/sculta/run`` instead of the generation queue, since Sculta is a small CPU
program that finishes in seconds and holds no GPU memory.
"""

from ruinedfooocus.core.translation_manager import localize

PREFIX = "sculta:"
GROUP = "sculta"


def action(template) -> str | None:
    template = str(template or "")
    return template.removeprefix(PREFIX) if template.startswith(PREFIX) else None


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

    task = localize("Mesh tools", locale)
    units = {
        "mm": localize("Millimetres", locale),
        "cm": localize("Centimetres", locale),
        "m": localize("Metres", locale),
        "in": localize("Inches", locale),
    }
    views = {
        "quad": localize("Four views", locale),
        "iso": localize("Isometric", locale),
        "front": localize("Front", locale),
        "back": localize("Back", locale),
        "left": localize("Left", locale),
        "right": localize("Right", locale),
        "top": localize("Top", locale),
    }
    formats = {
        "step": localize("STEP (CAD)", locale),
        "3mf": localize("3MF (3D printing)", locale),
        "stl": "STL",
        "obj": "OBJ",
        "glb": "GLB",
    }
    return [
        (
            "decimate",
            localize("Decimate", locale),
            localize(
                "Reduces the triangle count while keeping the shape. The result has no "
                "texture: texture it again afterwards.",
                locale,
            ),
            "3d",
            [
                _option(
                    "percent",
                    localize("Keep triangles (%)", locale),
                    "INT",
                    50,
                    localize("The share of triangles the result keeps.", locale),
                    min=1,
                    max=99,
                    step=1,
                )
            ],
        ),
        (
            "unwrap",
            localize("Unwrap UVs", locale),
            localize(
                "Makes a new UV layout for texturing. The old texture no longer fits and "
                "is removed. Slow on dense or non-manifold meshes: decimate first.",
                locale,
            ),
            "3d",
            [
                _option(
                    "angle",
                    localize("Seam angle", locale),
                    "FLOAT",
                    45.0,
                    localize("Edges sharper than this angle become seams.", locale),
                    min=1,
                    max=89,
                    step=1,
                ),
                _option(
                    "margin",
                    localize("Island margin", locale),
                    "FLOAT",
                    0.01,
                    localize("Space between UV islands.", locale),
                    min=0.0,
                    max=0.2,
                    step=0.005,
                    advanced=True,
                ),
            ],
        ),
        (
            "inspect",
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
            "export",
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
        (
            "render",
            localize("Render studio preview", locale),
            localize("Renders a clay studio picture of the mesh as a PNG.", locale),
            "image",
            [
                _option(
                    "view",
                    localize("View", locale),
                    "COMBO",
                    "quad",
                    localize("Four views shows front, right, top and isometric.", locale),
                    choices=list(runner.VIEWS),
                    choice_labels=views,
                ),
                _option(
                    "size",
                    localize("Size (pixels)", locale),
                    "INT",
                    1024,
                    localize("Width and height of the picture.", locale),
                    min=256,
                    max=2048,
                    step=64,
                ),
            ],
        ),
    ], task


def editor_rows(locale=None) -> list[dict]:
    """Rows for the Editor's 3D workflow list, installed or not (the Editor offers
    to install Sculta when it is missing)."""
    from ruinedfooocus.backends.sculta import runtime
    from ruinedfooocus.features.generation.template_options import with_targets

    if runtime.asset_name() is None:
        return []
    installed = runtime.installed() is not None
    rows, task = _rows(locale)
    return [
        dict(
            template=PREFIX + name,
            title=f"{title} · Sculta",
            description=description,
            tasks=[task],
            makes=makes,
            images=0,
            videos=0,
            audios=0,
            models=1,
            prompt=False,
            negative=False,
            voice_ref=False,
            installed=installed,
            missing=[] if installed else ["Sculta"],
            engine="sculta",
            options=with_targets(options, GROUP),
        )
        for name, title, description, makes, options in rows
    ]
