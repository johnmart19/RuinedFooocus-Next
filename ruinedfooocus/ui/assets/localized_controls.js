/* Static captions in app HTML and the hardcoded controls in pinned Gradio widgets. */
(() => {
  if (window.__rfLocalizeControls) return;

  const native = {
    Fullscreen: "shell.fullscreen",
    "Remove Image": "shell.remove_image",
    "Upload file": "shell.upload_file",
    "Capture from camera": "shell.capture_from_camera",
    "Paste from clipboard": "shell.paste_from_clipboard",
    Copy: "shell.copy",
    "Reset to default value": "shell.reset_default_value",
    "Empty value": "shell.empty_value",
    "chatbot conversation": "chat.conversation",
    Close: "image_processing.close",
    "Click to upload or drop files": "shell.click_to_upload_or_drop_files",
  };
  const selector =
    '[data-rf-i18n], [data-rf-i18n-aria], [data-rf-native], button[aria-label], button[title], [role="log"], [aria-label="Empty value"], [aria-label="Click to upload or drop files"]';
  const nativeLabels = new WeakMap();
  let locale = "en";
  let observer;

  function message(id, fallback) {
    const catalogs = window.gradio_config?.i18n_translations;
    const key = "ruinedfooocus." + id;
    return catalogs?.[locale]?.[key] ?? catalogs?.en?.[key] ?? fallback;
  }

  function relabel(control) {
    const { rfI18n, rfI18nAria, rfI18nModel, rfI18nShortcut } = control.dataset;
    if (rfI18n) {
      const text = message(rfI18n, control.textContent);
      if (control.textContent !== text) control.textContent = text;
    }
    if (rfI18nAria) {
      const label = message(rfI18nAria, control.getAttribute("aria-label") || "").replace(
        "{model}",
        () => rfI18nModel ?? "",
      );
      if (control.getAttribute("aria-label") !== label) control.setAttribute("aria-label", label);
      if (rfI18nModel || rfI18nShortcut !== undefined) {
        const title = rfI18nShortcut ? `${label} (${rfI18nShortcut})` : label;
        if (control.title !== title) control.title = title;
      }
      return;
    }
    if (!control.closest(".gradio-container")) return;
    const labels = nativeLabels.get(control) || {};
    for (const attr of ["aria-label", "title"]) {
      const current = control.getAttribute(attr);
      const original = labels[attr]?.last === current ? labels[attr].original : current;
      if (!Object.hasOwn(native, original)) {
        delete labels[attr];
        continue;
      }
      const last = message(native[original], original);
      labels[attr] = { original, last };
      if (current !== last) control.setAttribute(attr, last);
    }
    if (Object.keys(labels).length) {
      nativeLabels.set(control, labels);
      if (!control.hasAttribute("data-rf-native")) control.setAttribute("data-rf-native", "");
    }
  }

  function scan(root) {
    if (root.matches(selector)) relabel(root);
    root.querySelectorAll(selector).forEach(relabel);
  }

  window.__rfLocalizeControls = (current) => {
    locale = current;
    if (!document.body) return;
    scan(document.body);
    if (observer) return;
    observer = new MutationObserver((records) => {
      for (const record of records) {
        if (record.type === "attributes" && record.target.matches(selector)) {
          relabel(record.target);
        }
        for (const node of record.addedNodes) {
          if (node.nodeType === Node.ELEMENT_NODE && node.isConnected) scan(node);
        }
      }
    });
    observer.observe(document.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["aria-label", "title", "data-rf-i18n", "data-rf-i18n-aria"],
    });
  };
})();
