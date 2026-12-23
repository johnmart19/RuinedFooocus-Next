import type { ModelConfigPayload } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { RouteStatus } from "@/components/workspace/RouteStatus";
import { useI18n } from "@/i18n/useI18n";

/** Which of the model's ComfyUI workflows runs. Automatic fits nearly always, so it stays
 * closed and names its choice. */
export function WorkflowPicker({
  templates,
  value,
  onChange,
  onRetry,
  sourceField,
}: {
  templates: ModelConfigPayload["templates"];
  value: string;
  onChange: (workflow: string) => void;
  onRetry?: () => void;
  sourceField?: string;
}) {
  const { t } = useI18n();
  const options = templates.workflows.map((workflow) => ({
    value: workflow.value,
    // Automatic names the workflow it will run for these inputs.
    label:
      !workflow.value && templates.active_mode
        ? `${t(workflow.label)} · ${t(templates.active_mode)}`
        : workflow.label,
  }));
  return (
    <CollapsibleSection
      title={t("Workflow")}
      subtitle={options.find((option) => option.value === value)?.label}
      fields={["workflow"]}
    >
      <RfSelect
        size="sm"
        ariaLabel={t("Workflow")}
        value={value}
        onChange={onChange}
        options={options}
        className="w-full"
      />
      {templates.route_state !== "failed" && (
        <RouteStatus
          state={templates.route_state}
          error={templates.route_error}
          onRetry={onRetry}
          sourceField={sourceField}
        />
      )}
      {templates.summary && <p className="rf-hint">{templates.summary}</p>}
    </CollapsibleSection>
  );
}
