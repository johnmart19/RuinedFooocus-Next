import { toolName } from "@/components/gallery/itemText";
import { useI18n } from "@/i18n/useI18n";
import { modelName } from "@/lib/modelName";

type Meta = Record<string, unknown>;

const present = (value: unknown) => value !== undefined && value !== null && value !== "";

/** The settings a result was made with, as a short list a person can read;
 * everything saved stays under "All settings". */
const GROUP_TITLES: Record<string, string> = {
  audiocpp: "This run",
  audiocpp_session: "Model settings",
  audiocpp_adapters: "Adapter",
};

const OPTION_LABELS: Record<string, string> = {
  "rf.mesh_quality": "3D quality",
  "rf.mesh_prepare": "Prepare drawings",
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

export function SettingsList({ meta }: { meta: Meta }) {
  const { t } = useI18n();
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
  else add(t("Model"), modelName(model));
  add(t("Seed"), get("seed", "Seed"));
  const width = get("width", "Width");
  const height = get("height", "Height");
  if (present(width) && present(height)) rows.push([t("Size"), `${width} × ${height}`]);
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
        String(value),
      ]);
    if (shown.length) sections.push({ title: GROUP_TITLES[group] || "", rows: shown });
  }
  for (const section of sections.filter((item) => !item.title)) rows.push(...section.rows);

  return (
    <div className="space-y-2">
      {rows.length > 0 && (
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
      )}
      {sections
        .filter((section) => section.title)
        .map((section) => (
          <div key={section.title} className="space-y-1">
            <div className="rf-label pt-1">{t(section.title)}</div>
            <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
              {section.rows.map(([label, value], index) => (
                <div key={`${label}-${index}`} className="contents">
                  <dt className="text-[var(--rf-text-dim)] whitespace-nowrap">{label}</dt>
                  <dd className="min-w-0 [overflow-wrap:anywhere]" title={value}>
                    {value}
                  </dd>
                </div>
              ))}
            </dl>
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
