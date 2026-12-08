import { useState } from "react";
import { EmotionBars } from "./components/EmotionBars";
import { ModelStatus } from "./components/ModelStatus";
import { EXAMPLES, GITHUB_URL, MODEL_ID } from "./config";
import { useClassifier } from "./model/useClassifier";
import "./App.css";

export default function App() {
  const { status, busy, prediction, classify } = useClassifier();
  const [previous, setPrevious] = useState("");
  const [utterance, setUtterance] = useState("");
  const ready = status.state === "ready";

  function run(prev = previous, utt = utterance) {
    if (ready) classify(prev, utt);
  }

  return (
    <main>
      <header>
        <h1>Emotion in Dialogue</h1>
        <p className="lead">
          Type something one person says in a conversation. The model predicts which of seven emotions it
          expresses (Ekman's six basic emotions, plus neutral). You can add what the other person said just
          before, because emotion in conversation often depends on context.
        </p>
      </header>

      <ModelStatus status={status} />

      <form
        onSubmit={(e) => {
          e.preventDefault();
          run();
        }}
      >
        <label htmlFor="previous">
          Previous turn <span className="hint">(optional)</span>
        </label>
        <textarea
          id="previous"
          rows={2}
          value={previous}
          placeholder="What the other person just said"
          onChange={(e) => setPrevious(e.target.value)}
        />

        <label htmlFor="utterance">Utterance</label>
        <textarea
          id="utterance"
          rows={2}
          value={utterance}
          placeholder="The sentence to classify"
          onChange={(e) => setUtterance(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              run();
            }
          }}
        />

        <button type="submit" disabled={!ready || busy || !utterance.trim()}>
          {busy ? "Thinking…" : "Predict emotion"}
        </button>
      </form>

      <div className="examples">
        <span className="hint">Try an example:</span>
        {EXAMPLES.map((ex) => (
          <button
            key={ex.utterance}
            type="button"
            className="chip"
            disabled={!ready}
            onClick={() => {
              setPrevious(ex.previous);
              setUtterance(ex.utterance);
              run(ex.previous, ex.utterance);
            }}
          >
            {ex.utterance}
          </button>
        ))}
      </div>

      {prediction && <EmotionBars prediction={prediction} />}

      <section className="about">
        <h2>About the model</h2>
        <p>
          DistilRoBERTa fine-tuned on DailyDialog, a dataset of everyday written conversations, using the
          two previous turns as context. It reaches 78% accuracy on the DailyDialog test set. Most
          conversation is neutral, so the model is cautious: it often labels mild emotions as neutral.
        </p>
        <p>
          The project also tests how well emotion models trained on Reddit comments transfer to dialogue
          (not well), and compares against TF-IDF and a zero-shot LLM.
        </p>
      </section>

      <footer>
        <a href={GITHUB_URL}>Code and results on GitHub</a> ·{" "}
        <a href={`https://huggingface.co/${MODEL_ID}`}>Model card</a> · Built with React, TypeScript and
        Transformers.js
      </footer>
    </main>
  );
}
