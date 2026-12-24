"""RF's node for 3D workflows that build a model from one picture."""


class RFKeepFigure:
    """The rough 3D shape without loose pieces the picture does not show.

    Pixal3D places every point of its cube in the picture, yet now and then it fills points
    at the cube's edge with nothing behind them: blocks floating beside the figure, and a
    worse face. A piece apart from the main one that lies outside the figure's outline is
    such an invention."""

    CATEGORY = "RuinedFooocus/3d"
    RETURN_TYPES = ("VOXEL",)
    FUNCTION = "keep"
    # Less of a loose piece than this behind the figure: it is not in the picture.
    SHOWN = 0.25

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "voxel": ("VOXEL",),
                "conditioning": ("CONDITIONING",),
                "image": ("IMAGE",),
            }
        }

    def keep(self, voxel, conditioning, image):
        import numpy as np
        import torch
        from scipy import ndimage

        pack = conditioning[0][1].get("proj_feat_pack") if conditioning else None
        if not pack or voxel.data.ndim != 4 or len(voxel.data) != 1 or len(image) != 1:
            return (voxel,)
        filled = voxel.data[0].bool().cpu().numpy()
        parts, count = ndimage.label(filled, np.ones((3, 3, 3)))
        if count < 2:
            return (voxel,)
        from comfy.ldm.trellis2 import model as projection

        resolution, side = filled.shape[0], image.shape[1]
        points = torch.from_numpy(np.argwhere(filled))
        coords = torch.cat([torch.zeros(len(points), 1, dtype=points.dtype), points], 1)
        scale, matrix, angle = (
            pack[name].float().cpu()
            for name in ("mesh_scale", "transform_matrix", "camera_angle_x")
        )
        world, _batch = projection._coords_to_proj_world(coords, resolution, scale)
        spots, _depth, _valid = projection._project_points_to_image(
            world[None], matrix[:1], angle[:1], side
        )
        # The picture arrives cut out on black. A point is a whole cell wide.
        figure = ndimage.binary_fill_holes(image[0].amax(-1).cpu().numpy() > 0.02)
        figure = ndimage.distance_transform_edt(~figure) <= 1.5 * side / resolution
        across, down = spots[0].round().long().clamp(0, side - 1).numpy().T
        inside = spots[0].numpy()
        inside = ((inside >= 0) & (inside < side)).all(1) & figure[down, across]
        part_of = parts[tuple(points.numpy().T)]
        sizes = np.bincount(part_of, minlength=count + 1)
        shown = np.bincount(part_of, inside, count + 1) / np.maximum(sizes, 1)
        lost = shown < self.SHOWN
        lost[[0, int(sizes.argmax())]] = False
        if not lost.any():
            return (voxel,)
        print(f"[3D] Left out {int(lost.sum())} loose pieces beside the figure", flush=True)
        data = voxel.data.clone()
        data[0][torch.from_numpy(lost[parts]).to(data.device)] = 0
        return (type(voxel)(data),)


def keep_figure(prompt):
    """Put ``RFKeepFigure`` between the rough shape and the fine one of a workflow that
    knows where each point lies in its one picture."""
    pixal = [n for n in prompt.values() if n["class_type"] == "Pixal3DConditioning"]
    if len(pixal) != 1:
        return
    for node in list(prompt.values()):
        link = node["inputs"].get("voxel")
        if node["class_type"] != "Trellis2ShapeStage" or not isinstance(link, list):
            continue
        source = prompt.get(str(link[0]), {}).get("class_type")
        if source != "VaeDecodeStructureTrellis2":
            continue
        name = f"{link[0]}:figure"
        prompt[name] = {
            "class_type": "RFKeepFigure",
            "inputs": {
                "voxel": link,
                "conditioning": node["inputs"]["positive"],
                "image": pixal[0]["inputs"]["image"],
            },
        }
        node["inputs"]["voxel"] = [name, 0]


def use_seed(prompt, seed):
    """Every stage of a 3D workflow starts from the job's seed: with several samplers the
    template kept its own, so generating again gave the same model again."""
    for node in prompt.values():
        if node["class_type"] == "KSampler" and isinstance(node["inputs"].get("seed"), int):
            node["inputs"]["seed"] = seed
