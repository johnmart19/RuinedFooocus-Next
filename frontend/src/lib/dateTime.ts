/** "Dec 24, 2026, 5:19 AM" in the app's language, or English when the browser does not know it. */
export const dateTime = (date: Date, locale: string): string =>
  new Intl.DateTimeFormat([locale, "en"], { dateStyle: "medium", timeStyle: "short" }).format(date);
