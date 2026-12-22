# Image to prompt

**Images → Prompt tools → Image to prompt** turns a picture into a prompt. Upload one, or
tick **Describe the current image**. Edit the result, then **Apply to prompt** or **Append to prompt**.

| Setting                    | What it does                                                                                                                         |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| Write for                  | The model the prompt is for. The default follows the model chosen in Images.                                                         |
| Prompt style               | Tags, detailed, concise, cinematic or FLUX. Each model starts with the one it reads best.                                            |
| Engine                     | Auto uses the anime tagger for drawn characters and a local vision model for the rest. Florence-2 answers when no vision model does. |
| Vision model               | Auto picks the best installed one that fits the graphics card.                                                                       |
| Recognize anime characters | Names the character and series (PixAI tagger, 1.3 GB, downloaded on first use).                                                      |

## Models it writes for

`features/prompting/prompt_targets.py` holds one entry per model: the quality tags its maker puts
first, and how its prompts are written. Anima, Illustrious, NoobAI and Pony get Danbooru tags.
Ideogram, FLUX, Qwen Image, Krea 2, Z-Image and MOSS get sentences, with the words in the
picture quoted exactly. To support another model, add a `Target`.

## Test

- `python tools/check_cpu.py test_image_to_prompt.py`
- Judge a prompt by its result: generate from it with the model it was written for and compare
  the new picture with the original.

`GET /api/v1/prompting/caption-options` lists the choices; `POST /api/v1/prompting/caption`
writes the prompt.
