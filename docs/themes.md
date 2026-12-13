# Themes

Open **Settings → Appearance & Language**. Choose **Dark**, **Light**, **Soft** or **Monochrome** from the **Theme** selector (`RfSelect`) to restyle the Tauri window / browser immediately and persist the choice to the active profile via `PUT /api/v1/settings` and `localStorage` (`rf_theme`). Selecting a theme updates `<html data-theme="...">` without reloading the app. You can also adjust **Text scale** (`85%`–`125%`, persisted via `--rf-font-scale` / `rf_font_scale`) independently of browser zoom.

## Built-in palettes

All themes share CSS custom properties in [frontend/src/styles/index.css](../frontend/src/styles/index.css) with explicit `color-scheme` (`dark` or `light`), system Segoe UI typography (`"Segoe UI Variable Text", "Segoe UI", system-ui, ...`), segmented tab bars (`.rf-segmented`), custom dark-compatible `RfSelect` portal dropdowns, and `.rf-hw-*` hardware matrix rows:

- **Dark** (`dark`, default): Matches original RuinedFooocus warm neutral obsidian charcoal surfaces (`#141414` background, `#1b1b1b` sidebar, `#1e1e1e` panels, `#262626` inputs, `#2e2e2e` selected state) paired with the burnt-orange accent (`#e05a1b` / `#f97316`).
- **Light** (`light`): Warm stone neutral palette (`#f4f4f2` background, `#fafaf9` sidebar/inputs, `#ffffff` panels, `#c2410c` accent).
- **Soft** (`soft`): Muted slate charcoal surfaces (`#181a1f`–`#22262e`) with cyan sky accent (`#38bdf8`).
- **Monochrome** (`monochrome`): High-contrast grayscale (`#0e0e0e`–`#1a1a1a`) with neutral light accent (`#e5e5e5`).

*(Legacy Hugging Face Gradio Space theme downloads were retired when Gradio was replaced by the React + Tauri frontend.)*

## Validation

```powershell
cd frontend
npm.cmd run typecheck
npm.cmd run build
venv\Scripts\python.exe ..\tools\check_cpu.py test_server_api.py
```
