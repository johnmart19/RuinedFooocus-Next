# Themes

Open **Settings → Appearance & Language**. Everything here applies at once and is remembered in
that browser or in the desktop app; nothing is reloaded.

- **Theme**: click a sample. Dark: Ember (default), Midnight, Aurora, Neon, Plum, Forest, Honey,
  Graphite and Pure black (for OLED screens). Light: Paper, Daylight, Blossom, Mint and Latte.
- **Follow the system's light and dark mode**: choose one dark and one light theme; the app
  switches between them with Windows or Linux.
- **Accent color**: the theme's own, ten ready colors, or your own. The app makes it lighter or
  darker where text and buttons would otherwise be hard to read.
- **Background glow**: Off, Soft or Strong.
- **Corners**: Not rounded, Slightly round or Round.
- **Spacing**: Compact shows more at once, Roomy leaves more air.
- **Reset to default** puts the four style options back and keeps the theme.
- **Text scale**: 85% to 125%, independent of the browser's zoom.

## How a theme is made

[frontend/src/lib/themes.ts](../frontend/src/lib/themes.ts) describes a theme with a few values:
the hue and strength of its surfaces, how light the page is, its accent and the second color of
its glow. `themeTokens` works out every color variable from them in OKLCH, where equal steps look
equal in every hue, and `applyLook` sets them on `<html>`. To add a theme, add a line to `THEMES`
and its name to the translations; the sample draws itself.

Text is made lighter or darker until it reaches 4.5:1 on every surface, also over the glow, and
icons and field edges until 3:1. `themes.test.ts` checks every theme with every accent and glow.

Corners and spacing change Tailwind's own radius and spacing variables in
[index.css](../frontend/src/styles/index.css), so components follow without knowing about them.
Panels on the page let some glow through; what floats over the page (dialogs, menus) is solid.
Nothing is blurred: that would cost the graphics card while it generates.

What each variable means, text sizes and shared components: [Design guide](design-guide.md).

## Validation

```powershell
cd frontend
npm.cmd run typecheck
npm.cmd test
npm.cmd run build
```
