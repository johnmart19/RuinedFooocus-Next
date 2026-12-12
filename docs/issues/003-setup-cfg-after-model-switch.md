# Pasted setup once kept the model's CFG after a model switch

- **ID:** RF-ISSUE-003.
- **Status / decision:** Deferred, non-blocking; recorded by the coding session on
  12.12.2026 after three failed reproductions, pending the owner's confirmation.
- **Owner:** Gallery setup reuse and Create model-defaults wiring.
- **Source:** Paste generation parameters as added in commit
  `11fade41` (feature `paste-generation-parameters`), before the progress policy of
  `a7b560fb`. Model Nova Anime AL v8.0 (`NovaAnimeAMV8029B.safetensors`, SHA-256
  `cc10cba2072f9d14104dba715bcf273456cae31e0930cb84bd4e1a9fac045051`), GPU launch on an
  RX 7900 XTX with a fresh profile whose image model was not installed.
- **Evidence / reproduction:** The first Use pasted setup after launch switched the
  image model to Nova Anime AL and left CFG at 8 (the model's recommended value)
  instead of the pasted 5; the page read 960×1680 and 30 steps as pasted. Applying
  again without a model switch gave CFG 5 with Own settings. Three later pastes,
  two of them switching the model on a cold start, all gave CFG 5. Observation only
  (DOM reads in the isolated browser); no receipt was kept.
- **Impact / available boundary:** A pasted setup can rarely keep the new model's
  CFG. Applying the setup again, or checking CFG before Generate, gives the pasted
  value. The guided-workflow cases of the same stale-read pattern are fixed and
  tested (`b0ab61e3`).
- **Next bounded action:** On a cold GPU launch with a profile whose image model
  differs from the pasted one, paste the same parameters five times, each after a
  restart, and record CFG, Performance and the order of the `base_model_name` and
  `performance_selection` change events in the browser network log. Stop after five
  runs; if none shows CFG 8, close as not reproducible.
- **Acceptance:** Either a reproduction with the event order that causes it and a
  fix whose test reads the post-update values, or five clean runs recorded here.
