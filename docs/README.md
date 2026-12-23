# Documentation

RF is a local desktop app for image generation and editing on ComfyUI's official
workflows, with an optional local Chat. Every guide describes the current state only.

| Task                                                              | Guide                                                          |
| ----------------------------------------------------------------- | -------------------------------------------------------------- |
| Install, choose CUDA/ROCm/CPU, diagnose runtime failures          | [Runtimes and troubleshooting](runtime-and-troubleshooting.md) |
| Create, edit, prompt, Chat and reuse Gallery results              | [User guide](user-guide.md)                                    |
| Turn a picture into a prompt for a chosen model                   | [Image to prompt](image-to-prompt.md)                          |
| Download a Chat candidate while using the active model            | [Chat preparation](chat-preparation.md)                        |
| Create, edit and save an assistant                                | [Chat assistants](chat-assistants.md)                          |
| Save preferences, profiles and startup choices                    | [Settings](settings.md)                                        |
| Connect agents and programs: API, MCP, Chat tools                 | [API, MCP and Chat tools](api-and-mcp.md)                      |
| Know where each kind of model comes from and keep RF's lists live | [Model sources](model-sources.md)                              |
| Choose a theme                                                    | [Themes](themes.md)                                            |
| Design a page or a control                                        | [Design guide](design-guide.md)                                |
| Choose model and output folders                                   | [Folder selection](paths.md)                                   |
| Place model weights and retain legacy folder aliases              | [Model folders](model-folders.md)                              |
| Customize One Button lists, presets and wildcards                 | [Prompt data](prompt-data.md)                                  |
| Select or contribute UI languages                                 | [Localization](localization.md)                                |
| Change code, run focused checks and publish features              | [Development](development.md)                                  |
| Find UI, service, resources and native backend owners             | [Architecture](architecture.md)                                |
| How models, tasks and options come from ComfyUI                   | [ComfyUI-native design](comfyui-native-design.md)              |
| Development status, open work and rules for the next session      | [Desktop app status](tauri-migration.md)                       |
| Understand platform APIs, package boundaries and qualification    | [Integration contracts](integrations/README.md)                |

Preview and configuration actions do not imply generation. The guides distinguish
saved preferences, the current request and actions that load a model. CPU contracts,
browser checks, image quality and physical GPU qualification are separate evidence.
