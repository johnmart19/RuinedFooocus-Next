/**
 * How an image Editor run ends. A run finished while another page was open says
 * where the result is; only a successful run says it is ready. A cancelled run
 * (an aborted request) says nothing: the person stopped it.
 */
export type EditOutcome = "ready" | "done" | "failedAway" | "failed" | null;

export function editOutcome(
  result: "success" | "failure" | "cancelled",
  awayFromImages: boolean,
): EditOutcome {
  if (result === "cancelled") return null;
  if (result === "failure") return awayFromImages ? "failedAway" : "failed";
  return awayFromImages ? "ready" : "done";
}
