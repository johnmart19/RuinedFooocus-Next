const fence = {
  context(reference) {
    const image = typeof reference === "object" && reference.image === true;
    const id = image ? reference.id : reference;
    const node = document.getElementById(id);
    if (!node) return null;
    const values = Array.from(node.querySelectorAll("input,textarea,select"), (input) => [
      input.value,
      input.checked,
    ]);
    if (image)
      values.push(
        ...Array.from(node.querySelectorAll("img"), (item) => [
          "image",
          item.currentSrc || item.src,
        ]),
      );
    const text = JSON.stringify(values);
    if (!node.rfPromptContext) {
      node.rfPromptContext = { revision: 0, text };
      const changed = () => {
        node.rfPromptContext.revision++;
      };
      node.addEventListener("input", changed);
      node.addEventListener("change", changed);
    }
    if (text !== node.rfPromptContext.text) {
      node.rfPromptContext.revision++;
      node.rfPromptContext.text = text;
    }
    return { id: reference, ...node.rfPromptContext };
  },
  draft(id) {
    const node = document.getElementById(id)?.querySelector("textarea");
    if (!node) return null;
    if (!node.rfDraft) {
      node.rfDraft = { revision: 0, serial: 0, text: node.value };
      node.addEventListener("input", () => {
        node.rfDraft.revision++;
        node.rfDraft.text = node.value;
      });
    }
    const state = node.rfDraft;
    if (state.text !== node.value) {
      state.revision++;
      state.text = node.value;
    }
    return state;
  },
  // A prompt inside a closed Accordion or hidden Tab is not mounted, so nobody
  // can type in it. Its result must still be published; it is fenced only by
  // a per-prompt serial and by the stored value the request was built from.
  absent(id) {
    const store = (globalThis.rfAbsentPromptDrafts ||= {});
    return (store[id] ||= { serial: 0 });
  },
  capture(id, operation, values, config = {}) {
    const state = this.draft(id);
    // Any newer request, mounted or not, supersedes an unmounted one.
    const absent = ++this.absent(id).serial;
    if (!state)
      return [
        ...values.slice(0, -1),
        {
          operation,
          absent: true,
          serial: absent,
          text: values[config.prompt || 0],
        },
      ];
    if (state && config.revoke) state.revocation = (state.revocation || 0) + 1;
    const guard = state
      ? {
          operation,
          revision: state.revision,
          serial: ++state.serial,
          text: state.text,
          revocation: state.revocation || 0,
        }
      : null;
    if (state) {
      const original =
        config.revocation_input == null
          ? null
          : values[config.revocation_input]?.[config.revocation_guard_index ?? 4];
      guard.revoked = !!original && (original.revocation || 0) !== guard.revocation;
      guard.contexts = (config.contexts || []).map((id) => this.context(id)).filter(Boolean);
      values[config.prompt || 0] = state.text;
      const history = config.history_input === null ? null : values[config.history_input];
      guard.invalidHistory =
        Array.isArray(history) &&
        history.length > config.history_revision &&
        history[config.history_revision] !== state.revision;
    }
    return [...values.slice(0, -1), guard];
  },
  publish(id, result, count, config = {}) {
    const skip = () => ({ __type__: "update" });
    const unchanged = Array.from({ length: count + 1 }, skip);
    const guard = result?.guard;
    if (guard?.absent) return this.publishAbsent(id, result, guard, unchanged);
    const state = this.draft(id);
    if (!state || !guard || guard.serial !== state.serial) return unchanged;
    if (guard.revoked || (guard.revocation || 0) !== (state.revocation || 0)) return unchanged;
    // The app's own message for this request: keep the prompt and show why.
    if (result.error)
      return [
        ...unchanged.slice(0, -1),
        { __type__: "update", value: result.error, visible: true },
      ];
    const contextChanged = (guard.contexts || []).some(
      (context) => JSON.stringify(this.context(context.id)) !== JSON.stringify(context),
    );
    if (config.discard_context_stale && contextChanged) return unchanged;
    if (
      guard.invalidHistory ||
      contextChanged ||
      guard.revision !== state.revision ||
      guard.text !== state.text
    ) {
      return result.stale
        ? [...result.stale, { __type__: "update", value: result.message, visible: true }]
        : [...unchanged.slice(0, -1), { __type__: "update", value: result.message, visible: true }];
    }
    // This synchronous client callback validates the live textarea immediately
    // before Gradio applies its outputs. There is no second server round trip.
    const updates = result.updates;
    const value = typeof updates[0] === "string" ? updates[0] : updates[0]?.value;
    if (typeof value === "string") {
      state.revision++;
      state.text = value;
      if (config.history_output !== null && Array.isArray(updates[config.history_output])) {
        updates[config.history_output] = [...updates[config.history_output]];
        updates[config.history_output][config.history_revision] = state.revision;
      }
    }
    return [...updates, { __type__: "update", value: "", visible: false }];
  },
  publishAbsent(id, result, guard, unchanged) {
    if (guard.serial !== this.absent(id).serial) return unchanged;
    if (result.error)
      return [
        ...unchanged.slice(0, -1),
        { __type__: "update", value: result.error, visible: true },
      ];
    // The prompt was opened meanwhile and no longer holds the value this
    // request was built from: keep what is shown and say why.
    const node = document.getElementById(id)?.querySelector("textarea");
    if (node && node.value !== guard.text)
      return result.stale
        ? [...result.stale, { __type__: "update", value: result.message, visible: true }]
        : [...unchanged.slice(0, -1), { __type__: "update", value: result.message, visible: true }];
    return [...result.updates, { __type__: "update", value: "", visible: false }];
  },
};
