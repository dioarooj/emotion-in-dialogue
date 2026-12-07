// Shared by index.html (browser) and the Node smoke test.
export async function loadClassifier(tf, modelId) {
  const tokenizer = await tf.AutoTokenizer.from_pretrained(modelId);
  const model = await tf.AutoModelForSequenceClassification.from_pretrained(modelId, { dtype: "q8" });
  return async function classify(previousTurn, utterance) {
    const opts = { truncation: true, max_length: 128 };
    const inputs = previousTurn.trim()
      ? tokenizer(previousTurn, { ...opts, text_pair: utterance })
      : tokenizer(utterance, opts);
    const { logits } = await model(inputs);
    const z = Array.from(logits.data);
    const m = Math.max(...z);
    const e = z.map((v) => Math.exp(v - m));
    const sum = e.reduce((a, b) => a + b, 0);
    return e
      .map((v, i) => ({ label: model.config.id2label[i], score: v / sum }))
      .sort((a, b) => b.score - a.score);
  };
}
