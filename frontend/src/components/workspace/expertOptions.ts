/** Workflow settings named after how a model works inside, not after what they do for the
 * result: they belong with the advanced options, whatever the workflow's author chose. */
const EXPERT =
  /\b(shift|sampling|subsampling|bit depth|color space|latent|voxel|threshold|algorithm|timestamps|slg|llm|enhancer seed|coords|iterations|individual masks)\b/i;

/** Splits a workflow's main settings into those people change and those for experts. A
 * setting the model needs is never put away. */
export function splitExpert<T extends { label: string; required?: boolean }>(
  options: T[],
): { common: T[]; expert: T[] } {
  const isExpert = (option: T) => !option.required && EXPERT.test(option.label);
  return {
    common: options.filter((option) => !isExpert(option)),
    expert: options.filter(isExpert),
  };
}
