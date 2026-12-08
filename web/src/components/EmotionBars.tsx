// Shows the model's prediction: the top emotion, then a bar for every label.
import { EMOTIONS } from "../config";
import type { Prediction } from "../model/useClassifier";

export function EmotionBars({ prediction }: { prediction: Prediction }) {
  const [top] = prediction.scores;
  const style = EMOTIONS[top.label] ?? EMOTIONS.neutral;

  return (
    <section className="result" aria-live="polite">
      <div className="top" style={{ borderColor: style.color }}>
        <span className="top-emoji" aria-hidden>{style.emoji}</span>
        <div>
          <div className="top-label" style={{ color: style.color }}>{top.label}</div>
          <div className="top-sub">
            {(top.score * 100).toFixed(0)}% confident · {prediction.ms} ms
            {prediction.previous.trim() ? " · used the previous turn" : ""}
          </div>
        </div>
      </div>

      <ul className="bars">
        {prediction.scores.map(({ label, score }) => {
          const e = EMOTIONS[label] ?? EMOTIONS.neutral;
          const pct = score * 100;
          return (
            <li key={label}>
              <span className="bar-label">{e.emoji} {label}</span>
              <span className="track">
                <span className="fill" style={{ width: `${pct}%`, background: e.color }} />
              </span>
              <span className="pct">{pct.toFixed(1)}%</span>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
