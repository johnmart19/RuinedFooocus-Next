import { formatSize } from "./formatSize.ts";

/** What the server found on this PC (packaging/hardware_report.py). No folders or names. */
export interface HardwareReport {
  app?: string | null;
  system: string;
  processor?: string | null;
  cores?: number | null;
  threads?: number | null;
  memory_total?: number | null;
  memory_free?: number | null;
  disk_free?: number | null;
  gpus: Array<{
    name: string;
    memory?: number | null;
    driver?: string | null;
    integrated?: boolean;
  }>;
  torch: { version?: string | null; kind?: string | null };
  running?: string | null;
  comfyui?: string | null;
  llama: string[];
  audio_cpp?: string | null;
  update: { checked_at?: number | null; ok?: boolean | null };
  problems: Array<{ text: string; action: string }>;
}

type Translate = (text: string, vars?: Record<string, string | number>) => string;

const DEVICES: Record<string, string> = {
  cuda: "NVIDIA (CUDA)",
  rocm: "AMD (ROCm)",
  xpu: "Intel (XPU)",
  openvino: "Intel (OpenVINO)",
};

/** The report as rows of name and value, for the page. */
export function reportRows(
  report: HardwareReport,
  t: Translate,
  locale?: string,
): Array<[string, string]> {
  const join = (...parts: Array<string | null | undefined | false>) =>
    parts.filter(Boolean).join(" · ");
  const device = (kind?: string | null) =>
    !kind ? "" : kind === "cpu" ? t("Processor (CPU)") : (DEVICES[kind] ?? kind);
  const missing = t("Not installed");
  const checked = report.update.checked_at
    ? new Date(report.update.checked_at * 1000).toLocaleString(locale, {
        dateStyle: "medium",
        timeStyle: "short",
      })
    : t("Never");
  const cards = report.gpus.length
    ? report.gpus.map((gpu): [string, string] => [
        t("Graphics card"),
        join(
          gpu.name,
          gpu.integrated ? t("shares the PC's memory") : formatSize(gpu.memory),
          gpu.driver && t("driver {version}", { version: gpu.driver }),
        ),
      ])
    : [[t("Graphics card"), t("None found")] as [string, string]];
  return [
    ["RuinedFooocus", report.app || t("Unknown")],
    [t("System"), report.system],
    [
      t("Processor"),
      join(
        report.processor || t("Unknown"),
        Boolean(report.cores) && t("{count} cores", { count: report.cores ?? 0 }),
      ),
    ],
    [
      t("Memory (RAM)"),
      report.memory_total
        ? join(
            formatSize(report.memory_total),
            report.memory_free != null &&
              t("{size} free", { size: formatSize(report.memory_free) }),
          )
        : t("Unknown"),
    ],
    ...cards,
    [t("Free disk space"), report.disk_free != null ? formatSize(report.disk_free) : t("Unknown")],
    ["PyTorch", join(report.torch.version || missing, device(report.torch.kind))],
    [t("Pictures run on"), device(report.running) || t("Unknown")],
    ["ComfyUI", report.comfyui || missing],
    [
      "llama.cpp",
      report.llama.join(", ") || t("Not installed yet: RF downloads it when it is needed"),
    ],
    ["audio.cpp", report.audio_cpp || t("Not installed yet: RF downloads it when it is needed")],
    [
      t("Last update check"),
      join(
        checked,
        report.update.ok === false && t("the update was undone"),
        report.update.ok && t("no problems"),
      ),
    ],
  ];
}

/** The report as plain English text, for whoever helps: the same rows, then the problems. */
export function reportText(report: HardwareReport): string {
  const english: Translate = (text, vars) =>
    Object.entries(vars ?? {}).reduce(
      (out, [key, value]) => out.replaceAll(`{${key}}`, String(value)),
      text,
    );
  const rows = reportRows(report, english, "en-GB").map(([name, value]) => `${name}: ${value}`);
  const problems = report.problems.length
    ? report.problems.map((item) => `- ${item.text} ${item.action}`)
    : ["none"];
  return ["RuinedFooocus system report", "", ...rows, "", "Problems found:", ...problems].join(
    "\n",
  );
}
