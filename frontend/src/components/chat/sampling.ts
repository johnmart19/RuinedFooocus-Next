/** The sampling a chat begins with. */
export const SAMPLING = {
  temperature: 0.7,
  // Reasoning models think before answering; 1024 tokens often ended them mid-thought.
  max_tokens: 4096,
  top_p: 0.95,
  top_k: 40,
  repeat_penalty: 1.1,
  min_p: 0.05,
};
