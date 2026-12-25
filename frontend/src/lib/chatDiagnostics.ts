type Translate = (text: string, vars?: Record<string, string | number>) => string;
type Facts = Record<string, unknown>;

/** The part of /api/v1/chat/models the page describes. */
export interface ChatRuntime {
  models: unknown[];
  selected?: string;
  selected_projector?: string;
  active_model?: string | null;
  load_state?: Facts | string | null;
  vision_projector?: string | null;
  runtime_snapshot?: Facts | null;
  moe_cache?: Facts | null;
  runtime_info?: string;
}

const fileName = (path?: string | null) => (path ? (path.split(/[\\/]/).pop() ?? path) : "");
const facts = (value: unknown): Facts =>
  value && typeof value === "object" && !Array.isArray(value) ? (value as Facts) : {};
const words = (value: unknown) => (typeof value === "string" ? value : "");

/** What Chat runs now as rows of name and value; what is not known has no row. */
export function chatFacts(data: ChatRuntime, t: Translate): Array<[string, string]> {
  const snapshot = facts(data.runtime_snapshot);
  const effective = facts(snapshot.effective);
  const placement = facts(snapshot.placement);
  const layers = facts(placement.layers);
  const moe = facts(data.moe_cache);
  const phase =
    typeof data.load_state === "string" ? data.load_state : words(facts(data.load_state).phase);
  const states: Record<string, string> = {
    ready: t("Ready"),
    failed: t("Failed"),
    cancelled: t("Cancelled"),
  };
  const context = Number(effective.context ?? placement.context ?? 0);
  const total = Number(layers.total ?? 0);
  const rows: Array<[string, string]> = [
    [t("Active model"), fileName(data.active_model) || t("None loaded")],
    [t("Load state"), phase ? (states[phase] ?? t("Loading...")) : t("Idle")],
    [t("Runs on"), words(effective.backend) || words(facts(snapshot.runtime_identity).backend)],
    [t("Context window"), context > 0 ? t("{count} tokens", { count: context }) : ""],
    [
      t("Layers on the graphics card"),
      total > 0 ? t("{done} of {total}", { done: Number(layers.offloaded ?? 0), total }) : "",
    ],
    [t("Fell back because"), words(snapshot.fallback_reason)],
    [
      t("Processor's share of the MoE work"),
      moe.active === true && typeof moe.effective_share === "number"
        ? `${Math.round(moe.effective_share * 100)}%`
        : "",
    ],
    [t("Active projector"), data.active_model ? fileName(data.vision_projector) || t("None") : ""],
    [t("Selected model"), fileName(data.selected) || t("None")],
    [t("Selected projector"), fileName(data.selected_projector) || t("Auto")],
    [t("Installed local models"), String(data.models.length)],
    [
      t("Installed llama.cpp"),
      // "**llama.cpp:** b13701 / llama-b13701-bin-win-vulkan-x64": the names only.
      words(data.runtime_info)
        .replace(/\*\*llama\.cpp:\*\*\s*/, "")
        .split("\n")[0],
    ],
  ];
  return rows.filter(([, value]) => value);
}
