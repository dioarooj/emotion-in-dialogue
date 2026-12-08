// Runs the browser model (8-bit ONNX, the same file the web demo uses) on the
// DailyDialog test set with two turns of context, and saves every prediction
// with its probabilities. The Python scripts in src/ analyse the output.
//
// Usage, from the web/ folder after `npm install`:
//   node scripts/predict-dailydialog.mjs
// Writes ../results/predictions/onnx-q8_ctx2_test-dailydialog.csv
import { AutoModelForSequenceClassification, AutoTokenizer } from "@huggingface/transformers";
import { parquetReadObjects } from "hyparquet";
import { mkdirSync, writeFileSync } from "node:fs";

const MODEL_ID = "Aro231/emotion-in-dialogue";
const DATA_URL =
  "https://huggingface.co/datasets/li2017dailydialog/daily_dialog/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet";
const LABELS = ["neutral", "anger", "disgust", "fear", "joy", "sadness", "surprise"];
const DD_LABELS = LABELS; // DailyDialog ids 0..6 map to these names in this order
const CONTEXT = 2;
const OUT_DIR = new URL("../../results/predictions/", import.meta.url);

console.log("Downloading the DailyDialog test set…");
const res = await fetch(DATA_URL);
if (!res.ok) throw new Error(`Download failed: ${res.status} ${res.statusText}`);
const rows = await parquetReadObjects({ file: await res.arrayBuffer() });
console.log(`${rows.length} dialogues`);

const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
const model = await AutoModelForSequenceClassification.from_pretrained(MODEL_ID, { dtype: "q8" });
const id2label = model.config.id2label;

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

const q = (s) => `"${String(s).replaceAll('"', '""')}"`;
const lines = [["dialog_id", "turn", "gold", "pred", ...LABELS.map((l) => `p_${l}`), "context", "text"].join(",")];
let n = 0;
const total = rows.reduce((a, r) => a + r.dialog.length, 0);
const start = Date.now();

for (const [d, row] of rows.entries()) {
  const turns = row.dialog.map((t) => String(t).trim());
  const emotions = row.emotion.map(Number);
  for (let t = 0; t < turns.length; t++) {
    const context = turns.slice(Math.max(0, t - CONTEXT), t).join(" </s> ");
    const opts = { truncation: true, max_length: 128 };
    const inputs = context ? tokenizer(context, { ...opts, text_pair: turns[t] }) : tokenizer(turns[t], opts);
    const { logits } = await model(inputs);
    const probs = softmax(Array.from(logits.data));
    const byLabel = Object.fromEntries(probs.map((p, i) => [id2label[i], p]));
    const pred = LABELS.reduce((best, l) => (byLabel[l] > byLabel[best] ? l : best), LABELS[0]);
    lines.push(
      [d, t, DD_LABELS[emotions[t]], pred, ...LABELS.map((l) => byLabel[l].toFixed(5)), q(context), q(turns[t])].join(","),
    );
    if (++n % 500 === 0) console.log(`${n}/${total} utterances, ${Math.round((Date.now() - start) / 1000)} s`);
  }
}

mkdirSync(OUT_DIR, { recursive: true });
const out = new URL("onnx-q8_ctx2_test-dailydialog.csv", OUT_DIR);
writeFileSync(out, lines.join("\n") + "\n");
console.log(`Saved ${n} predictions to ${out.pathname}`);
