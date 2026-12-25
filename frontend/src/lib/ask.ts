import { create } from "zustand";

export interface AskAction {
  value: string;
  label: string;
  tone?: "primary" | "danger" | "secondary";
}

/** One question to the user, shown by AskDialog in the app's own design. */
export interface Question {
  title: string;
  text?: string;
  /** What it is about, one per line: a file with its size, and why it stays. */
  items?: Array<{ name: string; detail?: string; problem?: string; note?: string }>;
  /** A text to enter; the answer is that text. */
  field?: { label: string; value: string; secret?: boolean };
  /** What Cancel says, where "Cancel" would leave open what goes on. */
  keep?: string;
  /** The buttons after Cancel. */
  actions: AskAction[];
}

type Open = Question & { answer: (value: string | null) => void };

export const useQuestion = create<{ open: Open | null }>(() => ({ open: null }));

/** Asks and waits: the chosen action's value (or the entered text), null for Cancel. */
export function ask(question: Question): Promise<string | null> {
  return new Promise((resolve) => {
    useQuestion.getState().open?.answer(null);
    const answer = (value: string | null) => {
      useQuestion.setState({ open: null });
      resolve(value);
    };
    useQuestion.setState({ open: { ...question, answer } });
  });
}

/** A yes-or-no question: the button names what happens, so nobody has to guess what "OK" does. */
export async function confirmAction(
  title: string,
  text: string,
  label: string,
  tone: AskAction["tone"] = "danger",
): Promise<boolean> {
  return (await ask({ title, text, actions: [{ value: "yes", label, tone }] })) === "yes";
}
