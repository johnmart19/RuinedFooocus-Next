/** Whether text ends with the settings line Civitai, Forge and A1111 copy
 * ("Steps: 30, Sampler: Euler a, CFG scale: 5, ..."). */
export function hasGenerationSettings(text: string): boolean {
  return /^\s*Steps:\s*\d+\s*,\s*[A-Z][\w ]*:/m.test(text);
}
