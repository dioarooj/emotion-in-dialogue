// A React "hook": a reusable piece of logic that components can call.
// It starts the background worker and gives the page simple values to show.
import { useCallback, useEffect, useRef, useState } from "react";
import type { FromWorker, Score } from "./types";

export type ModelStatus =
  | { state: "loading"; percent: number }
  | { state: "ready" }
  | { state: "error"; message: string };

export type Prediction = { previous: string; utterance: string; scores: Score[]; ms: number };

export function useClassifier() {
  const worker = useRef<Worker | null>(null);
  const nextId = useRef(0);
  const [status, setStatus] = useState<ModelStatus>({ state: "loading", percent: 0 });
  const [busy, setBusy] = useState(false);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const pending = useRef(new Map<number, { previous: string; utterance: string }>());

  useEffect(() => {
    const w = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    worker.current = w;
    w.onmessage = (event: MessageEvent<FromWorker>) => {
      const msg = event.data;
      if (msg.type === "progress") setStatus({ state: "loading", percent: msg.percent });
      else if (msg.type === "ready") setStatus({ state: "ready" });
      else if (msg.type === "error") setStatus({ state: "error", message: msg.message });
      else if (msg.type === "result") {
        const input = pending.current.get(msg.id);
        pending.current.delete(msg.id);
        // Only show the answer to the most recent request.
        if (input && msg.id === nextId.current) {
          setPrediction({ ...input, scores: msg.scores, ms: msg.ms });
          setBusy(false);
        }
      }
    };
    return () => w.terminate();
  }, []);

  const classify = useCallback((previous: string, utterance: string) => {
    if (!worker.current || !utterance.trim()) return;
    const id = ++nextId.current;
    pending.current.set(id, { previous, utterance });
    setBusy(true);
    worker.current.postMessage({ type: "classify", id, previous, utterance });
  }, []);

  return { status, busy, prediction, classify };
}
