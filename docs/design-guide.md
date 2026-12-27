# Design guide

How RuinedFooocus pages look and behave. Use it for every change to `frontend/src`.
Tokens and shared classes are in [index.css](../frontend/src/styles/index.css), shared
components in `frontend/src/components/ui`.

## Principles

1. **The next step is obvious.** One main button (`rf-btn-primary`) per view. Everything
   beside it is `rf-btn-secondary`, or `rf-btn-ghost` when used less.
2. **Common things first.** Show what most people change every time. Put the rest in a
   `CollapsibleSection` with a name that says what is inside. Never hide something used
   daily, and never remove a function.
3. **Plain words.** Say what a control does for the result, not how it is built. A technical
   name may follow in brackets when people look for it. No raw ids, no unnamed fields.
4. **Choosing beats writing.** Offer examples, presets and a starting value. Many people
   find it hard to describe what they want.
5. **Always say what happens.** Loading, working, done, failed and empty each have their own
   look. A failure says what to do next and keeps what the person typed.
6. **Calm surfaces, strong content.** Pictures carry the color. The accent marks the main
   action, the selection and the focus, nothing else.

## Tokens

| Use                       | Token                                                       |
| ------------------------- | ----------------------------------------------------------- |
| Page, sidebar, panel      | `--rf-bg`, `--rf-bg-sidebar`, `--rf-bg-panel`               |
| Input, hover, selected    | `--rf-bg-input`, `--rf-bg-hover`, `--rf-bg-selected`        |
| Text: main, second, hint  | `--rf-text`, `--rf-text-muted`, `--rf-text-dim`             |
| Accent as text or icon    | `--rf-accent-text`                                          |
| Accent as a filled button | `--rf-accent-fill` with `--rf-on-accent`                    |
| Accent as line or marker  | `--rf-accent`; soft background `--rf-accent-soft`           |
| States                    | `--rf-success`, `--rf-warning`, `--rf-danger`               |
| Lines                     | `--rf-border`, `--rf-border-strong`, `--rf-edge` (3:1 edge) |

Never write a color as hex or a Tailwind color name in a component: it breaks every
other theme. Text over a picture is the exception: white on `bg-black/70`.

## Text

| Role                 | Class        | Size  |
| -------------------- | ------------ | ----- |
| Page title           | `rf-title`   | 18 px |
| Section heading      | `rf-heading` | 14 px |
| Name of a control    | `rf-label`   | 13 px |
| Help below a control | `rf-hint`    | 12 px |

Nothing is smaller than 12 px (`text-xs`). Help is one short sentence. Headings and buttons
use sentence case: "Save to Gallery", not "Save To Gallery".

## Space and size

- Steps of 4 px. Inside a group `gap-2`, between groups `gap-4`, panels `p-4`.
- Controls are at least 32 px high, the main button 40 px. No target is under 24 px.
- Controls `rounded-lg`, panels and cards `rounded-xl`, dialogs `rounded-2xl`.
- Avoid a box inside a box: separate groups with space or one line.
- Pages of settings and text keep a readable width (`max-w-5xl`).

## Components

| Need                         | Use                                          |
| ---------------------------- | -------------------------------------------- |
| Top of a page                | `PageHeader`                                 |
| Nothing here yet             | `EmptyState`, with the next step as a button |
| A control with name and help | `Field`                                      |
| Only an icon                 | `IconButton` (always named)                  |
| A state or kind              | `Badge`                                      |
| Rarely used settings         | `CollapsibleSection`                         |
| Two to five choices          | `rf-segmented`; more: `RfSelect`             |
| A picture tile               | `rf-card`                                    |

## Access

- Text reaches 4.5:1, icons and field edges 3:1, in every theme and with any accent color.
- Everything works with the keyboard, focus is visible, Escape closes what is open.
- Color never carries a meaning alone: a word or an icon says it too.
- `prefers-reduced-motion` is respected. Motion lasts 100 to 200 ms and explains a change.
- Every picture has `alt`; a file that cannot be shown gets an icon, not a broken picture.

## Check a change

Look at it at 1440x900 and 1024x768, in **Ember** and **Paper**, with long
words (German), and with nothing installed. Then run in `frontend`:

```sh
npm run typecheck
npm test
npm run build
```

## Sources

[WCAG 2.2](https://www.w3.org/WAI/standards-guidelines/wcag/new-in-22/) and its
[target size](https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum) ·
[Progressive disclosure](https://uxtigers.com/post/progressive-disclosure) ·
[The articulation barrier](https://www.nngroup.com/articles/ai-articulation-barrier/) ·
[Design principles for generative AI](https://arxiv.org/abs/2401.14484) ·
[Windows app settings](https://learn.microsoft.com/en-us/windows/apps/design/app-settings/guidelines-for-app-settings)

## Logo

Two drawings in `frontend/public` are the source of every icon: `logo.svg`, and `logo-small.svg`
for 40 pixels and less, where the word "NEXT" cannot be read. After a change, export them again as
square pictures: `frontend/src-tauri/icons` and `logo.ico` (its 16 to 40 pixel sizes from the small
drawing), and `ruinedfooocus/resources/assets/logo.png`, which has no transparent corners because
RF also uses it as a picture. Then run `tools/generate_readme_art.py --app <address of a running RF>`.
