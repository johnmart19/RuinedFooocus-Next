import { toolName } from "@/components/gallery/itemText";
import { modelLabel } from "@/lib/modelLabels";
import { useAppStore } from "@/stores/useAppStore";
import { useI18n } from "@/i18n/useI18n";

type Meta = Record<string, unknown>;

const present = (value: unknown) => value !== undefined && value !== null && value !== "";

const GROUP_TITLES: Record<string, string> = {
  audiocpp: "This run",
  audiocpp_session: "Model settings",
  audiocpp_adapters: "Adapter",
};

const OPTION_LABELS: Record<string, string> = {
  "rf.mesh_quality": "3D quality",
  "rf.mesh_head": "Better face",
  "rf.mesh_prepare": "Prepare drawings",
  "rf.mesh_edit_model": "Model that redraws",
  "rf.mesh_sides": "Draw the other sides first",
  "rf.mesh_colours": "Match the picture's colours",
};

/** "18:11.sampling_mode.temperature" → "Sampling mode temperature"; "speed" → "Speed". */
function readableOption(name: string): string {
  if (OPTION_LABELS[name]) return OPTION_LABELS[name];
  const widget = /^[\d:]+\./.test(name) ? name.slice(name.indexOf(".") + 1) : name;
  const words = widget.replace(/^rf\./, "").replace(/[._]/g, " ").trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

function Rows({ rows }: { rows: Array<[string, string]> }) {
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
      {rows.map(([label, value], index) => (
        <div key={`${label}-${index}`} className="contents">
          <dt className="text-[var(--rf-text-dim)] whitespace-nowrap">{label}</dt>
          <dd className="min-w-0 [overflow-wrap:anywhere]" title={value}>
            {value}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** The settings a result was made with, as a short list a person can read;
 * everything saved stays under "All settings". */
export function SettingsList({ meta, kind }: { meta: Meta; kind?: string }) {
  const { t } = useI18n();
  const listed = useAppStore((s) => s.bootstrap?.checkpoints);
  // The Library's summary (Settings, Model, Options) or a result's saved file.
  const settings = (meta.Settings as Meta | undefined) || {};
  const get = (...keys: string[]) =>
    keys.flatMap((key) => [settings[key], meta[key]]).find(present);
  const rows: Array<[string, string]> = [];
  const add = (label: string, value: unknown, unit = "") => {
    if (present(value)) rows.push([label, `${String(value)}${unit}`]);
  };
  const model = get("Model", "base_model_name");
  // A tool's result carries the tool's id; the model it used is among its options.
  const tool = toolName(model);
  if (tool) add(t("Tool"), t(tool));
  else add(t("Model"), modelLabel(model, listed));
  add(t("Seed"), get("seed", "Seed"));
  const width = get("width", "Width");
  const height = get("height", "Height");
  // Sound and 3D models have no picture size; their files carry the page's default one.
  const flat = !kind || kind === "image" || kind === "video";
  if (flat && present(width) && present(height)) rows.push([t("Size"), `${width} × ${height}`]);
  add(t("Steps"), get("Steps", "steps"));
  add(t("CFG"), get("cfg", "Cfg"));
  add(t("Sampler"), get("sampler_name", "Sampler_name"));
  add(t("Scheduler"), get("scheduler", "Scheduler"));
  const duration = get("Duration", "duration");
  if (typeof duration === "number") rows.push([t("Length"), `${duration.toFixed(1)} s`]);
  add(t("Frames"), get("Frames", "video_length", "frames"));
  add(t("Frame rate"), get("Frame_rate", "video_frame_rate", "frame_rate"), " fps");
  // Saved options by group: audio.cpp keeps this run's values apart from the model
  // settings (which can share a name); a ComfyUI workflow's are under its template.
  const options = (meta.Options || meta.comfy_template_options) as Record<string, Meta> | undefined;
  const sections: Array<{ title: string; rows: Array<[string, string]> }> = [];
  for (const [group, values] of Object.entries(options || {})) {
    const shown = Object.entries(values || {})
      .filter(([, value]) => present(value) && typeof value !== "object")
      .map(([name, value]): [string, string] => [
        OPTION_LABELS[name] ? t(OPTION_LABELS[name]) : readableOption(name),
        typeof value === "boolean" ? t(value ? "On" : "Off") : String(value),
      ]);
    if (shown.length) sections.push({ title: GROUP_TITLES[group] || "", rows: shown });
  }
  for (const section of sections.filter((item) => !item.title)) rows.push(...section.rows);

  return (
    <div className="space-y-2">
      {rows.length > 0 && <Rows rows={rows} />}
      {sections
        .filter((section) => section.title)
        .map((section) => (
          <div key={section.title} className="space-y-1">
            <div className="rf-label pt-1">{t(section.title)}</div>
            <Rows rows={section.rows} />
          </div>
        ))}
      <details className="text-xs">
        <summary className="cursor-pointer text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]">
          {t("All settings")}
        </summary>
        <pre className="mt-1 text-[var(--rf-text-dim)] whitespace-pre-wrap break-all">
          {JSON.stringify(meta, null, 2)}
        </pre>
      </details>
    </div>
  );
}
