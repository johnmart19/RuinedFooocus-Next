# ComfyUI templates engine

RF runs the official ComfyUI workflow templates (package `comfyui-workflow-templates`,
installed with ComfyUI) through ComfyUI's own executor. A model or feature that ships
with an official template works in RF without model-specific code; RF adds only what
a template cannot express.

## What is implemented

| Part      | Module                                 | Behaviour                                                                                                                                                                                                             |
| --------- | -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Converter | `backends/comfy/workflow_templates.py` | Saved (UI) workflow → executable prompt: inlines subgraphs (inputs matched by name), maps widget values with each node's schema (V3 dynamic combos, seed control entries), drops notes, reroutes and comparison nodes |
| Controls  | `Workflow.controls`                    | The top-level subgraph's inputs (for example `text`, `text_1`, `seed`, `width`, `unet_name`), each resolved to the node widget it sets                                                                                |
| Binding   | `bind(workflow, values)`               | Applies RF values to controls, then `prune` resolves switches with a constant choice and drops branches no output reaches                                                                                             |
| Runner    | `backends/comfy/workflow_runner.py`    | `run(prompt, outputs, progress=, check_cancelled=)` validates with `execution.validate_prompt`, executes with one shared `PromptExecutor` (node cache kept between runs) and returns the written image files          |

Model files resolve through ComfyUI's folder lists, which RF fills with its model roots
(`backends/comfy/model_paths.py`), so a template finds RF's files by name.

## Coverage

All installed image templates are converted and validated in
`tests/test_workflow_templates.py`. With template data `0.1.157`, 96 of the 107 image
templates validate except for model files or input images that are not installed. The
rest need the image-editor state as an input or use a dynamic-group input; templates
whose only output is a mask, video or text are not image templates.

Measured on an RX 7900 XTX: the official Anima template with `anima-base-v1.0` at
1024×1024, 30 steps, takes 27 s cold and 19 s warm.

## How to use

```python
from ruinedfooocus.backends.comfy import workflow_templates as wt, workflow_runner

workflow = wt.load(wt.templates_root() / "image_anima_base_v1.json")
prompt = wt.bind(workflow, {"text": "a red fox in snow", "seed": 42, "width": 1024, "height": 1024})
files = workflow_runner.run(prompt, workflow.outputs)
```

ComfyUI must be initialised first (RF's startup does this).

## How to test

`python tools/check_cpu.py test_workflow_templates.py` (unit tests plus a CPU child
process that converts and validates every installed image template; about 15 s).

## Upgrading

A new ComfyUI or template release needs no change when the test above still passes.
If its share of valid templates drops, the failing template names are listed: extend
the converter for the new construct rather than adding per-template code.
