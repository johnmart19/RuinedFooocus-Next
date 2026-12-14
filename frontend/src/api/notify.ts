import { isTauri } from "@/api/client";

/** A system notification from the desktop app, only while its window is in the
 * background: finished work is visible without watching the app. */
export async function notifyInBackground(title: string, body: string): Promise<void> {
  if (!isTauri() || document.hasFocus()) return;
  try {
    const { isPermissionGranted, requestPermission, sendNotification } =
      await import("@tauri-apps/plugin-notification");
    let granted = await isPermissionGranted();
    if (!granted) granted = (await requestPermission()) === "granted";
    if (granted) sendNotification({ title, body });
  } catch {
    // Notifications are a convenience; never let them break event handling.
  }
}
