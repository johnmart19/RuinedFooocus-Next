"""RF's nodes for 3D models."""

# What RFKeepNumber saw, by the name RF gave: read once, after the run.
KEPT_NUMBERS: dict[str, float] = {}


class RFKeepNumber:
    """Passes a number on and tells RF what it was (the view angle a workflow found)."""

    CATEGORY = "RuinedFooocus/3d"
    RETURN_TYPES = ("FLOAT",)
    FUNCTION = "keep"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "value": ("FLOAT", {"forceInput": True}),
                "name": ("STRING", {"default": ""}),
            }
        }

    def keep(self, value, name):
        KEPT_NUMBERS[str(name)] = float(value)
        return (value,)


class RFSteadyPaint:
    """The paint of a side no picture shows, from three guesses.

    The model invents it, and now and then a stain or another skin tone with it. Such a
    slip is in one guess only, so each point takes the colours that agree. What the picture
    shows stays as the first paint has it."""

    CATEGORY = "RuinedFooocus/3d"
    RETURN_TYPES = ("VOXEL",)
    FUNCTION = "agree"
    # A guess this far from the others (of 1) counts about a third.
    APART = 0.1

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "voxel": ("VOXEL",),
                "second": ("VOXEL",),
                "third": ("VOXEL",),
                "positive": ("CONDITIONING",),
            }
        }

    def agree(self, voxel, second, third, positive):
        import copy

        import torch

        paints = [one.voxel_colors.float() for one in (voxel, second, third)]
        if not all(torch.equal(one.data, voxel.data) for one in (second, third)):
            return (voxel,)  # Not the same surface: nothing to compare.
        colours = [one[:, :3] for one in paints]
        apart = torch.stack(
            [sum((one - other).norm(dim=1) for other in colours) for one in colours]
        )
        weights = torch.softmax(-apart / self.APART, 0)
        mixed = (weights[..., None] * torch.stack(paints).to(weights)).sum(0)
        guided = positive[0][1].get("trellis2_texture_guide_voxels")
        seen = [one for one in (guided[0] if guided else ()) if len(one)]
        if seen:
            size = int(voxel.resolution)

            def key(places):
                batch, x, y, z = places.long().unbind(1)
                return ((batch * size + x) * size + y) * size + z

            places = voxel.data
            if places.shape[1] == 3:
                places = torch.nn.functional.pad(places, (1, 0))
            seen = torch.cat(seen).to(places.device)
            # The decoder may have stood the surface upright: (x, y, z) became (x, z, -y).
            upright = torch.stack([seen[:, 0], seen[:, 1], seen[:, 3], size - 1 - seen[:, 2]], 1)
            shown = max(
                (torch.isin(key(places), key(one)) for one in (seen, upright)),
                key=lambda one: int(one.sum()),
            )
            mixed[shown] = paints[0][shown]
        result = copy.copy(voxel)
        result.voxel_colors = mixed.to(voxel.voxel_colors)
        return (result,)


def steady_paint(prompt):
    """Two more guesses for a texture that a picture guides, and ``RFSteadyPaint`` for them."""
    found = [n for n in prompt.items() if n[1]["class_type"] == "Trellis2TextureGuideReencode"]
    if len(found) != 1:
        return
    encode, node = found[0]
    sampler = str(node["inputs"]["samples"][0])
    decode = [
        key
        for key, one in prompt.items()
        if one["class_type"] == "VaeDecodeTextureTrellis" and one["inputs"]["samples"][0] == encode
    ]
    if len(decode) != 1 or prompt.get(sampler, {}).get("class_type") != "KSampler":
        return
    decode = decode[0]
    seed = prompt[sampler]["inputs"]["seed"]
    if not isinstance(seed, int):
        return
    readers = [
        (one["inputs"], name)
        for one in prompt.values()
        for name, value in one["inputs"].items()
        if value == [decode, 0]
    ]
    guesses = {}
    for number, name in ((1, "second"), (2, "third")):
        again, colours = f"{sampler}:{name}", f"{decode}:{name}"
        inputs = prompt[sampler]["inputs"] | {"seed": (seed + 101 * number) % 2**64}
        prompt[again] = {"class_type": "KSampler", "inputs": inputs}
        inputs = prompt[decode]["inputs"] | {"samples": [again, 0]}
        prompt[colours] = {"class_type": "VaeDecodeTextureTrellis", "inputs": inputs}
        guesses[name] = [colours, 0]
    prompt["rf:paint"] = {
        "class_type": "RFSteadyPaint",
        "inputs": {"voxel": [decode, 0], **guesses, "positive": node["inputs"]["positive"]},
    }
    for inputs, name in readers:
        inputs[name] = ["rf:paint", 0]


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


class RFFrontViews:
    """The sides a multi-view 3D model builds from, with the front counted more than once.

    Pixal3D takes the average of what the sides show at each point: a parted fringe is only
    seen from the front, and three other sides vote against it."""

    CATEGORY = "RuinedFooocus/3d"
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")
    FUNCTION = "weigh"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "times": ("INT", {"default": 2, "min": 1, "max": 4}),
            }
        }

    def weigh(self, positive, negative, times):
        from comfy.ldm.trellis2 import model as projection

        pack = positive[0][1].get("proj_feat_pack") if positive else None
        count = int(pack.get("num_views", 1)) if pack else 1
        if times < 2 or count < 2 or len(pack["mesh_scale"]) != 1:
            return positive, negative
        order = [0] * times + list(range(1, count))
        weighed = {
            **pack,
            "num_views": len(order),
            "stages": {
                name: {
                    key: value[order]
                    if key.startswith("feature_map") and value is not None
                    else value
                    for key, value in stage.items()
                }
                for name, stage in pack["stages"].items()
            },
            **{name: pack[name][order] for name in ("transform_matrix", "camera_angle_x")},
        }
        old = positive[0][1]["trellis2_proj_feats"]
        shape = projection.compute_stage_proj_feats(
            weighed, "ss", dense_grid_resolution=16, batch_size=1, device=old.device
        ).to(old.dtype)
        extra = {"proj_feat_pack": weighed, "trellis2_proj_feats": shape}
        return tuple(
            [[tokens, {**values, **extra}] for tokens, values in side]
            for side in (positive, negative)
        )


def shape_views(prompt, wanted):
    """Build a multi-view workflow's shape from these sides only (``wanted``: "front back",
    or "front front left back right", where the front counts twice)."""
    names = str(wanted or "").split()
    for key, node in list(prompt.items()):
        if node["class_type"] != "Pixal3DMultiViewConditioning" or "front" not in names:
            continue
        for side in ("left", "back", "right"):
            if side not in names:
                node["inputs"].pop(side, None)
        times = names.count("front")
        if times < 2:
            continue
        name = f"{key}:front"
        for other in prompt.values():
            for inner, value in other["inputs"].items():
                if isinstance(value, list) and str(value[0]) == str(key):
                    other["inputs"][inner] = [name, value[1]]
        prompt[name] = {
            "class_type": "RFFrontViews",
            "inputs": {"positive": [key, 0], "negative": [key, 1], "times": times},
        }


class RFTextureFromMesh:
    """The textures of one mesh on the UV layout of another of the same shape.

    Every texel looks up the nearest spot of the old surface and takes its colour there.
    Baking from pictures of the model instead (Bake Texture From Views) shows a face 200
    pixels wide and leaves guesses where no camera looks: under arms, behind hair."""

    CATEGORY = "RuinedFooocus/3d"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("base_color", "metallic", "roughness")
    FUNCTION = "transfer"
    SAMPLES = 1_500_000  # Points on the old surface, at least one for each triangle.
    NEAR = 6  # Points looked at for each texel.
    BATCH = 2_000_000

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": ("MESH",),
                "source": ("MESH",),
                "resolution": ("INT", {"default": 4096, "min": 64, "max": 8192}),
            }
        }

    def transfer(self, mesh, source, resolution):
        import torch

        v, f, _colors, uvs, _normals = _arrays(mesh)
        if uvs is None:
            raise ValueError("The new mesh has no UV layout.")
        old_v, old_f, old_colors, old_uvs, _ = _arrays(source)
        pictures = {}
        if old_uvs is not None:
            for name in ("texture", "metallic_roughness"):
                value = getattr(source, name, None)
                if value is not None:
                    pictures[name] = value[0].float().cpu()
        texels, triangle, share, covered = _spots(f, uvs, resolution)
        lookup = _Surface(old_v, old_f, self.SAMPLES)
        normals = _directions(v, f)
        base = torch.ones(len(triangle), 3)
        rough = torch.zeros(len(triangle), 3)
        for start in range(0, len(triangle), self.BATCH):
            part = slice(start, start + self.BATCH)
            corners = f[triangle[part]]
            points = (v[corners] * share[part][..., None]).sum(1)
            face, weights = lookup.nearest(points, normals[triangle[part]], self.NEAR)
            if old_colors is not None:
                base[part] = _mixed(old_colors[:, :3], old_f[face], weights)
            if pictures:
                uv = _mixed(old_uvs, old_f[face], weights)
                if "texture" in pictures:
                    base[part] *= _sampled(pictures["texture"], uv)
                if "metallic_roughness" in pictures:
                    rough[part] = _sampled(pictures["metallic_roughness"], uv)
        colour, other = (_filled(values, texels, covered) for values in (base, rough))
        grey = lambda channel: other[..., channel : channel + 1].expand(-1, -1, 3)[None]  # noqa: E731
        return colour[None], grey(2), grey(1)


class RFPaintedTexture:
    """A model's texture with the colours of the pictures baked onto it
    (features/generation/mesh_paint.py). As a node, because the bakes stay in memory:
    writing and reading ten 8K pictures took longer than all the rest."""

    CATEGORY = "RuinedFooocus/3d"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "paint"
    SIDES = 4

    @classmethod
    def INPUT_TYPES(cls):
        view = {"picture": ("IMAGE",), "marker": ("IMAGE",), "seen": ("MASK",)}
        views = {f"{name}_{i}": kind for i in range(cls.SIDES) for name, kind in view.items()}
        return {
            "required": {"texture": ("IMAGE",)},
            "optional": {"learnt": ("IMAGE",), **views},
        }

    def paint(self, texture, learnt=None, **given):
        import cv2
        import numpy as np
        import torch

        from ruinedfooocus.features.generation import mesh_paint

        def pixels(tensor):
            return (tensor[0].clamp(0, 1) * 255 + 0.5).to(torch.uint8).cpu().numpy()

        old = pixels(texture[..., :3])
        size = given["picture_0"].shape[1]
        if len(old) != size:  # Baked smaller for want of memory.
            old = cv2.resize(old, (size, size), interpolation=cv2.INTER_AREA)
        views = []
        for index in range(self.SIDES):
            if given.get(f"picture_{index}") is None:
                continue
            share = mesh_paint.arrived(old, pixels(given[f"marker_{index}"]))
            views.append((pixels(given[f"picture_{index}"]), share, pixels(given[f"seen_{index}"])))
        result = mesh_paint.recoloured(old, views, None if learnt is None else pixels(learnt))
        return (torch.from_numpy(result.astype(np.float32) / 255)[None],)


def _arrays(mesh):
    """(corners, triangles, colours, UVs, normals) of a mesh as tensors on the processor."""
    from comfy_extras.nodes_save_3d import get_mesh_batch_item

    v, f, *rest = get_mesh_batch_item(mesh, 0)
    return (
        v.float().cpu(),
        f.long().cpu(),
        *(None if value is None else value.float().cpu() for value in rest),
    )


def _directions(v, f):
    """The way each triangle faces."""
    import torch

    a, b, c = v[f].unbind(1)
    return torch.nn.functional.normalize(torch.linalg.cross(b - a, c - a), dim=1, eps=1e-20)


def _mixed(values, corners, weights):
    return (values[corners] * weights[..., None]).sum(1)


def _sampled(picture, uv):
    """The picture's colours at these UVs, between its pixels."""
    import torch

    size = picture.shape[:2]
    grid = (uv * 2 - 1).view(1, 1, -1, 2)
    if min(size) < 2:
        return picture[0, 0].expand(len(uv), -1)[:, :3]
    return torch.nn.functional.grid_sample(
        picture[..., :3].permute(2, 0, 1)[None], grid, align_corners=False, padding_mode="border"
    )[0, :, 0].T


def _spots(f, uvs, resolution):
    """The covered texels of a UV layout: (their numbers, triangles, weights, the mask)."""
    from ruinedfooocus.backends.comfy import uv_raster

    triangle, share, covered = uv_raster.rasterize(f.numpy(), uvs.numpy(), resolution)
    covered = covered.cpu()
    texels = covered.view(-1).nonzero().squeeze(1)
    return texels, triangle.cpu().view(-1)[texels], share.cpu().view(-1, 3)[texels], covered


def _filled(values, texels, covered):
    """The texture with every texel outside the layout's islands in the nearest colour: a
    mesh seen from afar mixes in what lies beside an island."""
    import cv2
    import numpy as np
    import torch

    size = covered.shape[0]
    whole = torch.zeros(size * size, 3)
    whole[texels] = values.clamp(0, 1)
    empty = (~covered).numpy().astype(np.uint8)
    _far, label = cv2.distanceTransformWithLabels(
        empty, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    owner = np.zeros(int(label.max()) + 1, np.int64)
    flat = label.reshape(-1)
    own = texels.numpy()
    owner[flat[own]] = own
    return whole[torch.from_numpy(owner[flat])].view(size, size, 3)


class _Surface:
    """Finds the nearest spot on a mesh, by points spread over its triangles."""

    def __init__(self, v, f, samples):
        import numpy as np
        import torch
        from scipy.spatial import KDTree

        self.v, self.f, self.normals = v, f, _directions(v, f)
        a, b, c = v[f].unbind(1)
        area = torch.linalg.cross(b - a, c - a).norm(dim=1)
        count = (area / area.sum().clamp_min(1e-20) * samples).ceil().clamp(1, samples).long()
        self.triangle = torch.repeat_interleave(torch.arange(len(f)), count)
        # Evenly spread (the R2 sequence); a triangle's only point is its middle.
        step = torch.arange(len(self.triangle), dtype=torch.float64)
        s, t = (step * 0.7548776662466927) % 1, (step * 0.5698402909980532) % 1
        over = s + t > 1
        s, t = torch.where(over, 1 - s, s), torch.where(over, 1 - t, t)
        weights = torch.stack([s, t, 1 - s - t], 1).float()
        weights[count[self.triangle] == 1] = 1 / 3
        points = _mixed(v, f[self.triangle], weights)
        self.tree = KDTree(points.numpy().astype(np.float32))

    def nearest(self, points, normals, near):
        """(triangle, weights) of the nearest spot whose surface faces the same way: a
        thin cloth's inside lies as near as its outside."""
        import os
        import torch

        workers = max(1, (os.cpu_count() or 4) - 4)  # The desktop keeps a few.
        _far, found = self.tree.query(points.numpy(), k=near, workers=workers)
        face = self.triangle[torch.from_numpy(found)]  # [points, near]
        a, b, c = self.v[self.f[face]].unbind(2)
        ab, ac, ap = b - a, c - a, points[:, None] - a
        d00, d01, d11 = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
        d20, d21 = (ap * ab).sum(-1), (ap * ac).sum(-1)
        size = d00 * d11 - d01 * d01
        whole = size.abs() > 1e-24
        size = torch.where(whole, size, torch.ones_like(size))
        s = torch.where(whole, (d11 * d20 - d01 * d21) / size, torch.full_like(size, 1 / 3))
        t = torch.where(whole, (d00 * d21 - d01 * d20) / size, torch.full_like(size, 1 / 3))
        weights = torch.stack([1 - s - t, s, t], -1).clamp_min(0)
        weights /= weights.sum(-1, keepdim=True)
        spot = (torch.stack([a, b, c], -2) * weights[..., None]).sum(-2)
        far = (spot - points[:, None]).norm(dim=-1)
        away = (self.normals[face] * normals[:, None]).sum(-1) < 0.2
        reach = far.min(1, keepdim=True).values
        best = (far + away * (reach + far.max(1, keepdim=True).values)).argmin(1)
        row = torch.arange(len(points))
        return face[row, best], weights[row, best]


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
