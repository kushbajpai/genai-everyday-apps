const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

for (const f of ["config.js", "content/library.js", "engine.js", "store.js"]) require(path.join(__dirname, "../web/js", f));
const { store } = globalThis.LS;

test("trimming coach data before saving keeps the same conversation objects", () => {
  // The coach holds a conversation while an answer streams in. A save in the meantime must not
  // swap that conversation for a copy, or the finished answer is lost.
  const conv = { id: "c1", title: "t", messages: Array.from({ length: 40 }, (_, i) => ({ role: "user", content: String(i) })) };
  const coach = { conversations: [conv], memory: [] };
  const out = store.compact("coach", coach);
  assert.equal(out.conversations[0], conv);
  assert.equal(conv.messages.length, 30);
  assert.equal(conv.messages[29].content, "39");
});

test("trimming keeps only the most recent 12 conversations", () => {
  const coach = { conversations: Array.from({ length: 15 }, (_, i) => ({ id: "c" + i, messages: [] })), memory: [] };
  assert.deepEqual(store.compact("coach", coach).conversations.map((c) => c.id), Array.from({ length: 12 }, (_, i) => "c" + (i + 3)));
});
