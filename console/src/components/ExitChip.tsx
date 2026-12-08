import { REASON_WORDS } from "../protocol";

type Kind = "good" | "retry" | "hard" | "budget" | "none";

const KIND: Record<string, Kind> = {
  held: "good",
  placed: "good",
  target_moved: "retry",
  target_out_of_view: "retry",
  wrong_object: "retry",
  unreachable_this_arm: "hard",
  blocked_by_other_arm: "hard",
  slipped: "hard",
  dropped: "hard",
  no_feasible_candidate: "hard",
  budget_spent: "budget",
  model_unavailable: "budget",
};

export function kindOf(word: string | undefined | null): Kind {
  return word && (REASON_WORDS as readonly string[]).includes(word) ? KIND[word] : "none";
}

/** A receipt's exit word as a coloured chip; a word outside the list (a stop reason, a run's end) is grey. */
export function ExitChip({ word }: { word: string | undefined | null }) {
  if (!word) return null;
  return <span className={`chip chip-${kindOf(word)}`}>{word}</span>;
}
