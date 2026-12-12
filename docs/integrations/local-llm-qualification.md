# Local default LLM qualification

The Chat default is [AtomicChat LFM3 on native llama.cpp](atomic-lfm3-default.md),
chosen by the maintainer; its quality is not qualified. This guide records how a
compact Chat candidate is qualified for 3 GB and 6 GB GPUs, what RF implements for the
candidates, and each candidate's result. Registry qualification entries
(`resources/model_metadata/qualification/language_*.json`) cite it as evidence.

## What is implemented

- **Candidate load profile.** For a content-verified candidate file (LFM2.5 1.2B Q8,
  Qwen3 1.7B Q8), RF fills only the settings you have not set: context 2048, output
  cap 256, batch 256, microbatch 128 and one slot. Saved values, explicit sampling and
  native CLI flags keep their meaning; other or mismatched files get no override.
  Clearing a numeric field in Settings removes the override instead of saving null.
- **LFM2.5 template correction.** The LFM2.5 GGUF's embedded template drops assistant
  tool-call history. For the exact Q8 file (1,246,253,888 bytes, SHA-256
  `f6b981dc…0d26a`) RF uses the publisher template
  `resources/chat_templates/lfm25-instruct-publisher.jinja` (SHA-256 `ba551d58…648b6`,
  shipped with its LFM Open License v1.0 attribution) on both engines (native
  `--chat-template-file`, embedded `CommonParams.chat_template`). An explicit custom
  native template still wins.
- **Qwen3 thinking.** Qwen3 1.7B keeps its own 4,100-byte template (SHA-256
  `57f1fd00…d0361`); after load it exposes Auto/Off/On thinking, and Off goes through
  the normal Chat control, without stripping reasoning or adding hidden prompts.
- **Tool truthfulness.** The app enforces tool eligibility and cancellation and reports
  completion itself; a model saying an image was generated is not evidence.

## How to qualify a candidate

1. Verify the file's SHA-256 and size against pinned Hub metadata.
2. Run the fixed 28-request rubric once on native llama.cpp and once on embedded
   xllamacpp (Vulkan), sequentially, with context 2048 and one slot. It covers plain
   chat, prompt-only versus image-tool requests, cancellation, fresh-context arithmetic
   with an exact-number answer, persona limits (Cat, Zug, Megumin), system-versus-user
   priority and preserving uncertainty in supplied reviewer text. Image tools are
   recorded, never executed.
3. Check the serialized requests first: one system message, correct persona and turn
   boundaries, the exact tools, caps and thinking control. Fix template or message
   defects before blaming the weights.
4. Any semantic failure fails the candidate; passing cases do not cancel it. Keep
   failed outputs and do not reroll a seed until it passes.
5. Weight size and allocation logs are not peak VRAM. 3 GB and 6 GB acceptance needs
   that hardware, and the Chat → image → Chat lifecycle is a separate case
   ([remaining acceptance](remaining-acceptance.md), R04 and R05).

Promote a default only after both engines, Chat, API, rewrite, enhancement, persona
switching and reviewer grounding pass.

## Results

Run on an RX 7900 XTX (Windows, Vulkan) with the fixed rubric:

| Candidate                    |  Weight bytes | Result                                                                                                                     | Vulkan model / KV / compute |
| ---------------------------- | ------------: | -------------------------------------------------------------------------------------------------------------------------- | --------------------------- |
| LFM2.5 1.2B Instruct Q8_0    | 1,246,253,888 | Failed, 12 pass / 16 fail: image calls in text-only roleplay, arithmetic 13 instead of 7, persona limits, lost uncertainty | 1186.25 / 24 / 16.50 MiB    |
| Qwen3 1.7B Q8_0              | 1,834,426,016 | Failed, 14 pass / 14 fail: explanations instead of the exact number, persona limits, reviewer text altered ("OPEN 24/1")   | 1743.77 / 224 / 13.50 MiB   |
| SmolLM3 3B Q4_K_M            | 1,915,305,312 | Failed after template repair: image calls for prompt-only requests, persona identity, lost uncertainty                     | 1819.10 / 144 / 20.63 MiB   |
| Granite 4.2 3B Q4_K_M        | 2,244,011,552 | Failed: arithmetic 24/27 instead of 7; system priority, schema and cancellation passed                                     | —                           |
| Qwen3.5 2B Q4_K_M            | 1,270,808,032 | Failed: image call for a prompt-only request, altered colours, claimed a cancelled image succeeded                         | —                           |
| Qwen2.5 7B abliterated-v2 Q4 | 4,683,074,560 | Failed: system priority, image call despite prompt-only instructions                                                       | —                           |
| Gemma 4 E4B (stock)          |       5.34 GB | Passed the sampled tool, system, arithmetic and grounding cases; too large for this default                                | —                           |

Candidate sources:

| File                           | Publisher @ revision                                                          | SHA-256                                                          |
| ------------------------------ | ----------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| Qwen3-1.7B-Q8_0.gguf           | Qwen/Qwen3-1.7B-GGUF @ 90862c4b9d2787eaed51d12237eafdfe7c5f6077               | 061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a |
| LFM2.5-1.2B-Instruct-Q8_0.gguf | LiquidAI/LFM2.5-1.2B-Instruct-GGUF @ 8ed288026e23958ad9dfa92d53ed773a8eee7125 | f6b981dcb86917fa463f78a362320bd5e2dc45445df147287eedb85e5a30d26a |
| SmolLM3-Q4_K_M.gguf            | ggml-org/SmolLM3-3B-GGUF @ 4965cb60b150737b68a0408c36aeefb65078f894           | 8334b850b7bd46238c16b0c550df2138f0889bf433809008cc17a8b05761863e |
| granite-4.2-3b-Q4_K_M.gguf     | ibm-granite/granite-4.2-3b-GGUF @ c40945d71cd90f249a56985e8155551a9188dc30    | e0406663965846ae22a403456eb826ccce5f450840491f71952f18a7cb78e7d5 |
| Qwen3.5-2B-Q4_K_M.gguf         | lmstudio-community/Qwen3.5-2B-GGUF @ bb84e11355a036e28f080c7793fa6d22b7c4e344 | 0bfe35afc9f05b7fac3fa04925e051ac7939a42a8a17ea11afc99701bea826cc |

SmolLM3's GGUF template ignores standard `tools`, drops tool-call history and leaves
the system turn open; its repair is a qualification fixture only, not shipped.

## How to test

`python tools/check_cpu.py test_compact_candidate.py test_qwen3_candidate.py` covers the
template selection and the candidate load profile on CPU. Rubric runs need a GPU and
scope from the current request.
