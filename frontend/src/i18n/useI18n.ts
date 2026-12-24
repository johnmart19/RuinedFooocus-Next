import { useCallback } from "react";
import { useAppStore } from "@/stores/useAppStore";

export function useI18n() {
  const messages = useAppStore((s) => s.messages);

  // The same function until the language changes: effects and memos may depend on it.
  const t = useCallback(
    (text: string, vars?: Record<string, string | number>): string => {
      let resolved = messages[text] ?? text;
      if (vars) {
        for (const [key, val] of Object.entries(vars)) {
          resolved = resolved.replaceAll(`{${key}}`, String(val));
        }
      }
      return resolved;
    },
    [messages],
  );

  return { t };
}
