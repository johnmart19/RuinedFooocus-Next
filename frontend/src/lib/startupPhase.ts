/** What the backend is doing at start-up, read from its latest log lines. */
export function startupPhase(logs: string[]): string {
  for (let index = logs.length - 1; index >= Math.max(0, logs.length - 40); index -= 1) {
    const line = logs[index];
    if (/Cloning |git_transport|clone /i.test(line))
      return "Downloading ComfyUI and its add-ons (first start or after an update)...";
    if (
      /Torch platform|torch-[0-9]|rocm|cuda|xpu/i.test(line) &&
      /install|download|collect/i.test(line)
    )
      return "Installing PyTorch for your GPU (first start or after an update, several GB)...";
    if (
      /^(\[stderr\] )?\s*(Collecting|Downloading|Installing|Processing|Using cached|Successfully installed|Requirement)/i.test(
        line,
      )
    )
      return "Installing Python packages (first start or after an update, takes a few minutes)...";
    if (/RF_SERVER_READY|Starting backend server|Uvicorn running/i.test(line))
      return "Opening the workspace...";
  }
  return "Initializing ComfyUI image runtime and model catalogue...";
}
