import assert from "node:assert/strict";
import { test } from "node:test";
import {
  handoffKind,
  imageInputModels,
  pathFromMediaUrl,
  textureWorkflow,
} from "../handoffRules.ts";

test("handoff buttons follow the file: picture, mesh or video", () => {
  assert.equal(handoffKind({ path: "C:/out/a.png" }), "image");
  assert.equal(handoffKind({ path: "C:/out/a.glb" }, "3d"), "mesh");
  // A Gaussian splat is 3D but nothing textures it.
  assert.equal(handoffKind({ path: "C:/out/a.spz" }, "3d"), null);
  assert.equal(handoffKind({ path: "C:/out/a.mp4" }, "video"), "video");
  assert.equal(handoffKind({ path: "C:/out/a.wav" }, "audio"), null);
});

test("Make 3D and Animate need an installed model that takes a picture", () => {
  const bootstrap = {
    checkpoints: [
      { label: "Text 3D", value: "t3d", kind: "3d", accepts: [] },
      { label: "Any video", value: "v1", kind: "video", accepts: ["image"] },
      { label: "I2V", value: "v2", kind: "video", needs: ["image"], accepts: ["image"] },
    ],
  };
  assert.deepEqual(imageInputModels(bootstrap, "3d"), []);
  // An image-to-video model comes first.
  assert.deepEqual(
    imageInputModels(bootstrap, "video").map((m) => m.value),
    ["v2", "v1"],
  );
});

test("Texture selects UltraTex, else a workflow that textures", () => {
  const rows = [
    { template: "mesh_cleanup", title: "Clean mesh", tasks: ["Repair"] },
    { template: "paint", title: "Paint", tasks: ["Texturing"] },
    { template: "ultratex_bake", title: "UltraTex", tasks: [] },
  ];
  assert.equal(textureWorkflow(rows)?.template, "ultratex_bake");
  assert.equal(textureWorkflow(rows.slice(0, 2))?.template, "paint");
  assert.equal(textureWorkflow(rows.slice(0, 1)), undefined);
});

test("a media URL gives back its file path", () => {
  assert.equal(
    pathFromMediaUrl("/api/v1/media/file?path=C%3A%2Fout%2Fa.png&token=x"),
    "C:/out/a.png",
  );
  assert.equal(pathFromMediaUrl("C:/out/a.png"), "C:/out/a.png");
  assert.equal(pathFromMediaUrl("https://example.com/a.png"), "");
});
