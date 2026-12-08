// The messages the page and the background worker send each other.

export type Score = { label: string; score: number };

// Page -> worker
export type ToWorker = { type: "classify"; id: number; previous: string; utterance: string };

// Worker -> page
export type FromWorker =
  | { type: "progress"; percent: number }
  | { type: "ready" }
  | { type: "error"; message: string }
  | { type: "result"; id: number; scores: Score[]; ms: number };
