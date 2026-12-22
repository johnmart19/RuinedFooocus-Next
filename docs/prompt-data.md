# Prompt data and customization

One Button Prompt runs on the `ruinedfooocus/features/prompting/one_button/` engine. It needs neither an LLM nor
image weights.

## Prompt tools

**Images → Prompt tools → One Button Prompt → Generate random prompt** writes a prompt into the prompt box, from the
chosen preset and an optional subject, in the format the selected checkpoint reads best. A subject you enter replaces
the preset's subject for that prompt; the preset stays as it is. **One Button Prompt options** has the
detailed choices; **Save preset** keeps them under a name of your own.

**New random prompt for every image** writes a new prompt for each image when you generate, instead of the typed one.
The prompt box says so and offers **Turn off**.

Only a line containing `---` (with optional spaces or tabs) separates image prompts.
Inline lettering such as `"LEFT---RIGHT"`, complete quoted
multiline text, and an escaped literal line `\---` stay unchanged in one prompt.
The escape is retained.
If unmatched quotes would combine across a separator,
RF reports an error; close or escape the quote before trying again.

**Prompt variations** lists variations with **Preview variations**; **Apply** uses one, and **Use all as a batch** puts
them all in the prompt box, separated by `---`.

**Rewrite with chat model** uses the local Chat model only after **Preview rewrite**. Read the suggestion,
then **Apply rewrite**. Suggestions cannot alter original
quoted lettering. Missing original LoRA/style/embedding references and wildcards are
retained; model-invented LoRA/style/embedding references are removed. These checks
protect literal syntax, not the semantic quality of generated wording.

Rewrite presets are text files in `prompt_presets` under the writable data root:
the first line is the display name and subsequent lines are instructions. Bundled
presets live in `ruinedfooocus/resources/prompt_presets`; legacy `llamas` files still
work. A prompt beginning with `system: ...` followed by a blank line provides a
one-off instruction.

## Source precedence

Custom One Button files are read from `random_prompt/userfiles/` under
`RF_DATA_DIR`, then the legacy clone directory and former package userfiles folder.
Bundled CSVs are read-only defaults. Listing presets, building the UI or loading
configuration does not create user directories or rewrite presets. Explicit preset
saves create a writable destination.

For a logical dataset such as `vehicles`, `vehicles_replace.csv` replaces the
bundled source. An addon applies to the selected logical name: if the source is
`vehicles_light`, its addon is `vehicles_light_addon.csv`; a replaced source uses
`vehicles_replace_addon.csv`. This retains the existing selected-source behavior.
Custom subjects, artists, outfits, prefixes, middle/suffix lists and antilists use
the same user-root resolver. Existing files are never moved by discovery.

Standalone wildcard files use the separate wildcard resolver: custom
`wildcards/name.txt` entries override official entries packaged in
`ruinedfooocus/resources/wildcards/`. Use `__name__` in a prompt. Random Style and
Random seed are separate controls; neither selects a new random prompt.

## CSV contract

CSV is UTF-8 with an optional BOM. Most lists use semicolons; the artist table
uses commas. Header behavior belongs to each logical caller, not to a filename
guess. Raw rows retain blanks, order and intentional duplicates. List projections
ignore physical empty rows. Scalar list projections retain their existing
case-insensitive deduplication. Gender filtering requires its second column;
malformed short rows produce diagnostics rather than indexing errors. Artist and
negative-word tables validate their required named columns.

Custom CSV syntax is strict. Existing packaged sources retain their legacy quoting
contract where necessary. Light and medium lists are tested by their actual
filenames; explicit user replacement takes priority. A parser bug fix may change the
output of previously malformed input.

## Cache and canonical token data

The process lazily caches immutable parsed rows and ordered artist projections by
file identity and parser settings. Changed, added or removed overrides are resolved
again; callers receive fresh mutable lists. No generated prompt or stochastic
selection is cached. Raw row order, artist weights and RNG call order remain
unchanged by caching. The cache has entry and retained-object memory limits; those
limits are not a claim about total process RSS.

The two small style CSVs use a separate content-keyed parsed cache, so same-size
edits refresh even when a filesystem or editor preserves timestamps. Unchanged
style contents reuse parsed rows. This does not scan or hash the large One Button
datasets or model files during style selection or generation.

`csvfiles/tokens.csv` is the canonical token dictionary. The old
`special_lists/tokenwriter.csv` logical name resolves to it instead of shipping a
second identical 590,381-row copy. Its first row is a real token, not a header.
The export helper writes a separate destination outside the packaged sources:

```python
from ruinedfooocus.features.prompting.one_button.csv_reader import export_token_dictionary

export_token_dictionary("tokens-copy.txt")
```

Sorting/deduplication is explicit and affects only the export. No pickle database,
startup token preloading or new storage dependency is required. Plain CSV remains
the editable authoritative format; ZIP distribution already compresses it. Retain
the bundled dataset attribution and One Button licensing when redistributing.

## Prompt integrity

Random and One Button results apply directly when the draft remains current; a
changed draft requires explicit application of the pending result. Preview before
applying variation or rewrite results. An outdated preview cannot overwrite later
prompt edits, and Undo checks that its result is still the current text.
Enhancement keeps the exact original and accepts only a bounded
addition; it rejects new numeric/directive syntax and obvious replacement commands.
These transport checks do not prove that an LLM addition is semantically neutral
or that an image model will follow every detail.
