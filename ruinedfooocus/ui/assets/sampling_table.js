let lastPayloadJson = null;
let modelContext = "";
let editVersion = 0;
const pendingEdits = new Map();
const renderedRows = new Map();
let tableShape = "";
let renderedBody = null;

function submitSamplingEdit(field, action, value) {
  const context = props.value?.context;
  if (!context || JSON.stringify(context) !== modelContext) return;
  pendingEdits.set(field, { action, value, version: ++editVersion });
  trigger("click", { context, edits: Object.fromEntries(pendingEdits), editVersion });
}

function renderSamplingTable() {
  const data = props.value || {};
  const context = JSON.stringify(data.context);
  const sameModel = context === modelContext;
  if (!sameModel) {
    modelContext = context;
    pendingEdits.clear();
  }
  for (const [field, edit] of pendingEdits) {
    if (edit.version <= data.editVersion) pendingEdits.delete(field);
  }
  const nextJson = JSON.stringify(data);
  const tbody = element.querySelector(".rf-sampling-body");
  if (!tbody || (nextJson === lastPayloadJson && tbody === renderedBody)) return;
  lastPayloadJson = nextJson;

  const noticeEl = element.querySelector(".rf-sampling-notice");
  const thSetting = element.querySelector(".rf-st-col-setting");
  const thValue = element.querySelector(".rf-st-col-value");
  const thSource = element.querySelector(".rf-st-col-source");
  const headers = data.headers || {};
  if (thSetting) thSetting.textContent = headers.setting || "Setting";
  if (thValue) thValue.textContent = headers.value || "Value";
  if (thSource) thSource.textContent = headers.source || "Source";

  if (noticeEl) {
    if (data.notice) {
      noticeEl.textContent = data.notice;
      noticeEl.hidden = false;
    } else {
      noticeEl.textContent = "";
      noticeEl.hidden = true;
    }
  }

  const rows = Array.isArray(data.rows) ? data.rows : [];
  const resetTitle = data.resetLabel || "Reset to default";
  const shape = JSON.stringify(
    rows.map(({ key, kind, choices, min, max, step }) => [key, kind, choices, min, max, step]),
  );
  if (!sameModel || shape !== tableShape || tbody !== renderedBody) {
    tbody.replaceChildren();
    renderedRows.clear();
    tableShape = shape;
    renderedBody = tbody;
  }

  for (const row of rows) {
    const draft = pendingEdits.get(row.key);
    const value = draft ? draft.value : row.value;
    let rendered = renderedRows.get(row.key);
    if (!rendered) {
      rendered = createSamplingRow(row, tbody);
      renderedRows.set(row.key, rendered);
    }
    const { labelSpan, control, controlWrap, resetBtn, srcWrap } = rendered;
    labelSpan.textContent = row.label || row.key || "";
    labelSpan.title = row.info || "";

    if (row.kind === "select") {
      const currentStr = String(value ?? "");
      if (control.value !== currentStr) {
        control.querySelector("[data-transient]")?.remove();
        if (
          currentStr &&
          !Array.from(control.options).some((option) => option.value === currentStr)
        ) {
          const option = document.createElement("option");
          option.value = option.textContent = currentStr;
          option.dataset.transient = "true";
          control.appendChild(option);
        }
        control.value = currentStr;
      }
    } else if (row.kind === "text") {
      control.textContent = String(value ?? "");
    } else {
      const currentStr = String(value ?? "");
      control.dataset.confirmed = currentStr;
      if (control.value !== currentStr && !control.dataset.editing) control.value = currentStr;
    }
    if (row.kind !== "text") control.setAttribute("aria-label", row.label || row.key);

    if (row.canReset && row.defaultValue !== undefined && row.defaultValue !== null) {
      resetBtn.dataset.resetValue = String(row.defaultValue);
      resetBtn.title = `${resetTitle}: ${row.defaultValue}`;
      if (!resetBtn.parentNode) controlWrap.appendChild(resetBtn);
    } else {
      resetBtn.remove();
    }

    const badgeKind = row.sourceKind || "preset";
    const badgeState = JSON.stringify([badgeKind, row.sourceUrl, row.sourceTitle, row.sourceLabel]);
    if (rendered.badgeState === badgeState) continue;
    rendered.badgeState = badgeState;
    const badgeEl = row.sourceUrl ? document.createElement("a") : document.createElement("span");
    badgeEl.className = `rf-st-badge rf-st-badge-${badgeKind}`;
    badgeEl.textContent = row.sourceLabel || "";
    if (row.sourceTitle) badgeEl.title = row.sourceTitle;
    if (row.sourceUrl) {
      badgeEl.href = row.sourceUrl;
      badgeEl.target = "_blank";
      badgeEl.rel = "noopener noreferrer";
    }
    srcWrap.replaceChildren(badgeEl);
  }
}

function createSamplingRow(row, tbody) {
  const tr = document.createElement("tr");
  tr.dataset.field = row.key || "";
  const labelSpan = document.createElement("span");
  labelSpan.className = "rf-st-label";
  const controlWrap = document.createElement("div");
  controlWrap.className = "rf-st-control-cell";
  let control;
  if (row.kind === "select") {
    control = document.createElement("select");
    control.className = "rf-st-select";
    for (const choice of row.choices || []) {
      const [label, value] = Array.isArray(choice) ? choice : [choice, choice];
      const option = document.createElement("option");
      option.value = String(value);
      option.textContent = String(label);
      control.appendChild(option);
    }
  } else if (row.kind === "text") {
    control = document.createElement("span");
    control.className = "rf-st-static";
  } else {
    control = document.createElement("input");
    control.type = "number";
    control.className = "rf-st-input";
    if (row.min !== undefined) control.min = String(row.min);
    if (row.max !== undefined) control.max = String(row.max);
    if (row.step !== undefined) control.step = String(row.step);
  }
  control.dataset.field = row.key;
  controlWrap.appendChild(control);
  const resetBtn = document.createElement("button");
  resetBtn.type = "button";
  resetBtn.className = "rf-st-reset";
  resetBtn.dataset.resetField = row.key;
  resetBtn.textContent = "↺";
  const srcWrap = document.createElement("div");
  srcWrap.className = "rf-st-source-wrap";
  for (const child of [labelSpan, controlWrap, srcWrap]) {
    const td = document.createElement("td");
    td.appendChild(child);
    tr.appendChild(td);
  }
  tbody.appendChild(tr);
  return { labelSpan, control, controlWrap, resetBtn, srcWrap };
}

function commitSamplingInput(target) {
  if (!target || !target.dataset || !target.dataset.field) return;
  delete target.dataset.editing;
  const field = target.dataset.field;
  let value = target.value;
  if (target.type === "number") {
    if (value === "") return;
    const parsed = Number(value);
    if (!Number.isFinite(parsed)) return;
    const min = target.min !== "" ? Number(target.min) : -Infinity;
    const max = target.max !== "" ? Number(target.max) : Infinity;
    const clamped = Math.min(max, Math.max(min, parsed));
    value = target.step === "1" ? Math.round(clamped) : Math.round(clamped * 10) / 10;
    target.value = String(value);
  }
  submitSamplingEdit(field, "edit", value);
}

element.addEventListener("change", (event) => commitSamplingInput(event.target));
element.addEventListener("input", (event) => {
  if (event.target.matches("input.rf-st-input")) event.target.dataset.editing = "true";
});
element.addEventListener("focusout", (event) => {
  const target = event.target;
  if (!target.matches("input.rf-st-input")) return;
  delete target.dataset.editing;
  if (target.value === "") target.value = target.dataset.confirmed || "";
});

element.addEventListener("click", (event) => {
  const btn = event.target.closest?.("button.rf-st-reset");
  if (!btn) return;
  const field = btn.dataset.resetField;
  const raw = btn.dataset.resetValue;
  if (!field) return;
  submitSamplingEdit(field, "reset_field", raw);
});

watch("value", renderSamplingTable);
renderSamplingTable();
