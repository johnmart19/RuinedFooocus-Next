# UI languages

**Settings → Appearance & Language → Language** changes display text in place
by loading the locale JSON from `/api/v1/i18n/{locale}` into the React i18n
store (`frontend/src/i18n/useI18n.ts`), without reloading the page. Prompt
drafts, Chat history, uploaded references, masks, model IDs and
unsaved controls are not translated or reset. The browser remembers this choice; `--language`
sets the default language of the backend's own messages. **Auto (system language)** uses the browser's preferred supported language.

The authenticated Guest interface attaches the same native catalogue and startup
locale initializer. Its labels resolve after login using the remembered browser
choice or the selected profile/CLI default, with English fallback. Guest mode
does not expose the owner's Settings or language picker, and this translation
setup does not expand its API, folder, installation or media permissions.

English is the complete fallback. Swedish, German, French, Spanish, Portuguese
(Brazil), Ukrainian, Russian, Japanese, Simplified Chinese, Traditional Chinese,
Korean, Italian, Polish, Dutch and Turkish cover every current English message ID
in the shipped UI catalogues. All are marked **draft**: they have not received
native-speaker linguistic review. English fallback remains available for missing
or malformed custom locale data. Backend exceptions, native diagnostics and
dynamic runtime messages may remain English rather than leaking frontend
translation markers into error messages. Complete catalogue coverage does not
mean that every visible runtime string is translated.

A test follows the
current English source IDs and placeholder counts, so coverage does not depend on a
fixed number of messages. Custom overrides can still be partial.

UI locale has no bearing on a model's language capabilities. No locale selection
rewrites prompts, model filenames, sampler protocol values, dataset rows or saved
metadata. Adding additional locales uses the same catalogue pipeline; no
model-specific language branch is required.

## Catalogue ownership

Model names, file identifiers, operation values and precision labels stay literal.

The authoritative catalogues are in `ruinedfooocus/resources/translations/`:

- `en.json` owns feature-prefixed message IDs and source wording.
- `<locale>.json` supplies reviewed or draft translations of those IDs.
- `manifest.json` declares display names and review status.
- `legacy-keys.json` maps older English-key calls to stable IDs. Existing custom
  `language/*.json` overrides in the writable data root remain read-only inputs.
- Some catalogue phrases are adapted from Gradio 6.33.0's Apache-2.0 language packs
  ([Gradio license](../ruinedfooocus/resources/translations/gradio-license.txt)).

There is no duplicate shipped `resources/language` catalogue. Catalogues are
validated for string values, duplicate IDs and matching placeholders, conversions
and format specifications. Missing or malformed locale data falls back to English.
The application never calls an LLM or a translation service to display the UI.

React components resolve translated captions directly via `t(...)` from
`frontend/src/i18n/useI18n.ts` and send `X-RF-Locale` on API calls.

## Widget labels and notices

Browser Auto matches regional Portuguese and Chinese tags to the nearest
shipped catalogue. Runtime notices use the requesting browser's selected locale.
The callback error adapter translates registered app messages and retains the
details returned by outside libraries. Raw runtime diagnostics may still contain
English. Localized choice labels keep the original dropdown values used by
profiles, the image backend, and Chat.

Accessibility labels and toolbar captions come from the same catalogue via `t(...)`. Use stable message IDs
and keep interpolated model names in the supplied data.

The size and model lists keep their backend values and your own names in every language. Chat uses the request's
language for model progress and messages.

## Contribute

```sh
python tools/check_translations.py --extract
python tools/check_translations.py
python tools/check_cpu.py
```

Extraction registers new presentation strings without rewriting existing IDs or
translations. Review generated IDs before committing; keep protocol/user values
out of the extraction set. Register backend static labels and messages
with `translate_ui`; `/api/v1/i18n/{locale}` serves the resolved client catalogue. The checker
flags raw literals passed directly to presentation properties even if their text
is present in the catalogue. Dynamic messages
can use `TranslationManager.translate(..., locale=..., escape=True)` when rendering
user-provided values as HTML. Never change a shared server locale from a client
callback.

In the desktop UI, every string a person reads goes through `t()`. The checker
reads `t("...")` and ``t(`...`)`` also when Prettier wraps the call,
`t(cond ? "A" : "B")`, error fallbacks (`err.message : "..."`, which `pushToast`
translates), `["key", "Label"]` lists and `label`/`hint`/`title` properties; each
must be registered. Three shared places translate for their callers: `RfSelect`
passes every option label (and its group) through `t()`, a label built of
" · " parts part by part; `pushToast` translates a registered message; code
outside components uses the store's `tr()`. Model, sampler and file names are
not registered and stay as they are. ComfyUI's own template titles, descriptions
and option tooltips come from ComfyUI in English. To find text the checker
cannot see (JSX text with no `t()`), switch the UI to Russian in the browser and
look for Latin words.

For a new locale, add its catalogue and manifest entry, preserve all placeholders,
then verify complete English fallback, core workflows, Unicode and expanded labels
at mobile and desktop sizes. Declare linguistic review honestly. `tools/check_translations.py`
covers the shipped locale catalogues; browser checks verify live language switching.

New source wording falls back to English until a translation is added.

Catalogue entries are removed only when no source can show them: the extraction
does not produce the message, its English text is neither a literal nor a
composed string in the application, tools or UI resources, and no test requires
it. Their `legacy-keys.json` aliases are removed with them. The English keys of
the retired upstream `language/en.json` keep their aliases, so an existing
custom `language/*.json` override that still names them continues to load.
