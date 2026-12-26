import { errorText } from "@/api/client";

/** Why the server refused, in its own words when it gave any. */
export const errorDetail = async (
  resp: Response,
  otherwise = String(resp.status),
): Promise<string> => errorText((await resp.json().catch(() => null))?.detail) || otherwise;
