// Routing rules for incoming messages, run inside the n8n Code node and in the tests.
// Input: the emotion API's prediction for one message. Output: where the message goes.
// Kept free of n8n globals so the same file can be tested with node:test.
const NEGATIVE = ["anger", "disgust", "fear", "sadness"];

const DEFAULTS = { escalateAt: 0.5, reviewAt: 0.25, positiveAt: 0.5 };

function route(prediction, options = {}) {
  const o = { ...DEFAULTS, ...options };
  const p = prediction.probabilities || {};
  const negative = NEGATIVE.reduce((s, k) => s + (p[k] || 0), 0);
  const top = prediction.label;
  if (NEGATIVE.includes(top) && prediction.confidence >= o.escalateAt) {
    return { route: "escalate", priority: "high", negative: round(negative), reason: `${top} ${round(prediction.confidence)}` };
  }
  if (negative >= o.reviewAt) {
    return { route: "review", priority: "normal", negative: round(negative), reason: `negative emotions together ${round(negative)}` };
  }
  if (top === "joy" && prediction.confidence >= o.positiveAt) {
    return { route: "positive", priority: "low", negative: round(negative), reason: `joy ${round(prediction.confidence)}` };
  }
  return { route: "standard", priority: "low", negative: round(negative), reason: `${top} ${round(prediction.confidence)}` };
}

function round(x) {
  return Math.round(x * 10000) / 10000;
}

module.exports = { route, NEGATIVE, DEFAULTS };
