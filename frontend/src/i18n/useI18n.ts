import { useAppStore } from "@/stores/useAppStore";

export function useI18n() {
  const messages = useAppStore((s) => s.messages);

  const t = (text: string, vars?: Record<string, string | number>): string => {
    let resolved = messages[text] ?? text;
    if (vars) {
      for (const [key, val] of Object.entries(vars)) {
        resolved = resolved.replaceAll(`{${key}}`, String(val));
      }
    }
    return resolved;
  };

  return { t };
}
