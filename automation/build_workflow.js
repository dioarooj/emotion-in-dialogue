// Writes emotion_triage.workflow.json: Webhook -> emotion API -> routing rules -> Switch -> reply.
// The routing code is copied from triage_rules.js so the workflow and the tests use the same rules.
//   node automation/build_workflow.js
const fs = require("fs");
const path = require("path");

const rules = fs.readFileSync(path.join(__dirname, "triage_rules.js"), "utf8")
  .replace("module.exports = { route, NEGATIVE, DEFAULTS };", "");

const codeNode = `${rules}
const out = [];
for (const item of $input.all()) {
  const req = $('Incoming message').item.json.body || {};
  const decision = route(item.json);
  out.push({ json: { id: req.id ?? null, text: req.text, label: item.json.label,
    confidence: item.json.confidence, ...decision } });
}
return out;`;

const queues = {
  escalate: { queue: "human-now", sla_minutes: 15 },
  review: { queue: "human-review", sla_minutes: 240 },
  positive: { queue: "testimonials", sla_minutes: 1440 },
  standard: { queue: "auto-reply", sla_minutes: 1440 },
};

const nodes = [
  {
    id: "a1", name: "Incoming message", type: "n8n-nodes-base.webhook", typeVersion: 2, position: [0, 300],
    webhookId: "5f7b8a2e-6c1d-4f3e-9a0b-2d4c6e8f1a3b",
    parameters: { httpMethod: "POST", path: "emotion-triage", responseMode: "responseNode", options: {} },
  },
  {
    id: "a2", name: "Emotion API", type: "n8n-nodes-base.httpRequest", typeVersion: 4.2, position: [220, 300],
    parameters: {
      method: "POST",
      url: "={{ $env.EMOTION_API_URL || 'http://127.0.0.1:8000' }}/v1/predict",
      sendBody: true, specifyBody: "json", jsonBody: "={{ JSON.stringify({ text: $json.body.text }) }}",
      options: { timeout: 10000 },
    },
  },
  {
    id: "a3", name: "Routing rules", type: "n8n-nodes-base.code", typeVersion: 2, position: [440, 300],
    parameters: { jsCode: codeNode },
  },
  {
    id: "a4", name: "By route", type: "n8n-nodes-base.switch", typeVersion: 3, position: [660, 300],
    parameters: {
      rules: {
        values: Object.keys(queues).map((r) => ({
          conditions: {
            options: { caseSensitive: true, leftValue: "", typeValidation: "strict" },
            conditions: [{ leftValue: "={{ $json.route }}", rightValue: r, operator: { type: "string", operation: "equals" } }],
            combinator: "and",
          },
          renameOutput: true, outputKey: r,
        })),
      },
      options: {},
    },
  },
];
const connections = {
  "Incoming message": { main: [[{ node: "Emotion API", type: "main", index: 0 }]] },
  "Emotion API": { main: [[{ node: "Routing rules", type: "main", index: 0 }]] },
  "Routing rules": { main: [[{ node: "By route", type: "main", index: 0 }]] },
  "By route": { main: [] },
};
Object.entries(queues).forEach(([r, q], i) => {
  const name = `Queue: ${q.queue}`;
  nodes.push({
    id: `q${i}`, name, type: "n8n-nodes-base.respondToWebhook", typeVersion: 1.1, position: [900, 120 + i * 130],
    parameters: { respondWith: "json", responseBody: `={{ JSON.stringify({ ...$json, queue: "${q.queue}", sla_minutes: ${q.sla_minutes} }) }}`, options: {} },
  });
  connections["By route"].main.push([{ node: name, type: "main", index: 0 }]);
});

const workflow = {
  id: "emotionTriage01", name: "Emotion triage", active: false, nodes, connections,
  settings: { executionOrder: "v1" }, pinData: {},
};
fs.writeFileSync(path.join(__dirname, "emotion_triage.workflow.json"), JSON.stringify(workflow, null, 2) + "\n");
console.log(`wrote ${nodes.length} nodes`);
