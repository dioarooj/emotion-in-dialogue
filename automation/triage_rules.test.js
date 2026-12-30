// node --test automation/*.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const { route } = require("./triage_rules.js");

const pred = (label, confidence, probs = {}) => ({
  label, confidence,
  probabilities: { neutral: 0, anger: 0, disgust: 0, fear: 0, joy: 0, sadness: 0, surprise: 0, [label]: confidence, ...probs },
});

test("a confident negative emotion is escalated", () => {
  const r = route(pred("anger", 0.73));
  assert.equal(r.route, "escalate");
  assert.equal(r.priority, "high");
});

test("weak negative emotions add up to a review", () => {
  const r = route(pred("neutral", 0.6, { anger: 0.1, sadness: 0.1, fear: 0.08 }));
  assert.equal(r.route, "review");
  assert.equal(r.negative, 0.28);
});

test("a negative top label below the escalation threshold goes to review, not escalate", () => {
  assert.equal(route(pred("sadness", 0.4)).route, "review");
});

test("joy and neutral", () => {
  assert.equal(route(pred("joy", 0.8)).route, "positive");
  assert.equal(route(pred("joy", 0.4)).route, "standard");
  assert.equal(route(pred("neutral", 0.9)).route, "standard");
  assert.equal(route(pred("surprise", 0.9)).route, "standard");
});

test("thresholds can be changed", () => {
  assert.equal(route(pred("fear", 0.4), { escalateAt: 0.3 }).route, "escalate");
  assert.equal(route(pred("neutral", 0.6, { anger: 0.3 }), { reviewAt: 1.01 }).route, "standard");
});

test("the committed workflow is built from these rules", () => {
  const wf = JSON.parse(fs.readFileSync(path.join(__dirname, "emotion_triage.workflow.json"), "utf8"));
  const code = wf.nodes.find((n) => n.type === "n8n-nodes-base.code").parameters.jsCode;
  const rules = fs.readFileSync(path.join(__dirname, "triage_rules.js"), "utf8").replace(/module\.exports.*\n/, "");
  assert.ok(code.startsWith(rules.trim()) || code.includes(rules.trim()));
  // every route has a branch that answers the webhook
  const sw = wf.nodes.find((n) => n.type === "n8n-nodes-base.switch");
  const keys = sw.parameters.rules.values.map((v) => v.outputKey);
  assert.deepEqual(keys, ["escalate", "review", "positive", "standard"]);
  assert.equal(wf.connections["By route"].main.length, keys.length);
  for (const branch of wf.connections["By route"].main) {
    const node = wf.nodes.find((n) => n.name === branch[0].node);
    assert.equal(node.type, "n8n-nodes-base.respondToWebhook");
  }
});

test("the code node runs as n8n would run it", () => {
  const wf = JSON.parse(fs.readFileSync(path.join(__dirname, "emotion_triage.workflow.json"), "utf8"));
  const code = wf.nodes.find((n) => n.type === "n8n-nodes-base.code").parameters.jsCode;
  const $input = { all: () => [{ json: pred("anger", 0.9) }] };
  const $ = () => ({ item: { json: { body: { id: 7, text: "this is outrageous" } } } });
  const out = new Function("$input", "$", code)($input, $);
  assert.equal(out.length, 1);
  assert.deepEqual([out[0].json.id, out[0].json.route, out[0].json.label], [7, "escalate", "anger"]);
});
