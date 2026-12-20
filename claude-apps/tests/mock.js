// Fake window.claude: sample (Claude), db, user and mcp, with realistic payloads.
(() => {
  const calls = []; window.__calls = calls;
  const LONG_JAVA = `public int[] twoSum(int[] nums, int target) {\n    Map<Integer, Integer> indexByValue = new HashMap<>(); // value -> index of the first time we saw it in the array\n    for (int i = 0; i < nums.length; i++) {\n        int complement = target - nums[i];\n        if (indexByValue.containsKey(complement)) return new int[] { indexByValue.get(complement), i };\n        indexByValue.put(nums[i], i);\n    }\n    return new int[0];\n}`;
  const LONG_PY = `def two_sum(nums: list[int], target: int) -> list[int]:\n    index_by_value: dict[int, int] = {}  # value -> index of the first time we saw it in the array\n    for i, n in enumerate(nums):\n        if target - n in index_by_value:\n            return [index_by_value[target - n], i]\n        index_by_value[n] = i\n    return []`;
  const quiz = (q) => ({ q, options: ["Option A that is fairly long to test wrapping in narrow screens", "Option B", "Option C", "Option D"], answer: 1, why: "Because B is right." });
  function answerFor(prompt) {
    const p = typeof prompt === "string" ? prompt : prompt.map((m) => m.content).join("\n");
    const lang = /Code language: Python/.test(p) ? "Python" : "Java";
    if (/Translate/.test(p)) {
      const wantPy = /into idiomatic Python/.test(p);
      return { template: wantPy ? LONG_PY : LONG_JAVA, solution: wantPy ? LONG_PY : LONG_JAVA };
    }
    if (/Create today's self-improvement plan/.test(p)) return {
      tip: { topic: "Communication", title: "Lead with the answer", body: "Put the conclusion first.", action: "Rewrite one message." },
      challenge: { title: "New route", body: "Walk a different way to work." },
      vibe: { tool: "Claude Code", title: "Plan first", body: "Ask for a plan.", steps: ["a", "b"], prompt: "Read src/ and propose a plan without editing files. ".repeat(3), pitfall: "Huge diffs." },
      lessons: [
        { topic: "English vocabulary", title: "Succinct", hindi: "संक्षिप्त (sankshipt)", body: "Brief and clear.", example: "A succinct note.", code: "", quiz: quiz("Which uses succinct correctly?") },
        { topic: "Java", title: "Records", body: "Immutable data carriers.", example: "", code: LONG_JAVA, quiz: quiz("What does a record not generate?") },
        { topic: "Python", title: "enumerate", body: "Index and item.", example: "", code: LONG_PY, quiz: quiz("What does enumerate yield?") },
        { topic: "GenAI", title: "RAG", body: "Retrieve then generate.", example: "", code: "", quiz: quiz("Why RAG?") }] };
    if (/principal engineer coaching/.test(p)) return {
      lesson: /LEARN/.test(p) ? { title: "Fundamentals", idea: "Latency vs throughput.", concepts: [{ term: "Latency (p99 tail latency at the load balancer)", meaning: "Time for one request." }],
        tradeoffs: [{ option: "Vertical scaling", pros: "Simple, no code changes, strong consistency stays easy", cons: "Hard ceiling, single point of failure, expensive at the top end" }, { option: "Horizontal", pros: "Elastic", cons: "Complexity" }],
        numbers: ["L1 cache ~1ns", "Datacenter round trip ~0.5ms"], flow: ["Client → LB", "LB → app servers"] } : null,
      recall: /REVIEW/.test(p) ? [quiz("q1"), quiz("q2"), quiz("q3")] : [],
      problem: { title: "Design a URL shortener", difficulty: "Easy", statement: "Design a service like bit.ly for 100M URLs/day.", requirements: "Functional: shorten, redirect. Non-functional: 99.99% availability.",
        hints: ["Think about ID generation", "Base62", "Cache hot keys"], solution: { approach: "Use base62 ids from a counter service.", components: ["API", "KV store"], bottlenecks: "Hot keys." } } };
    const dual = /"Python": the same/.test(p) && !window.__legacy;
    const code = dual ? { Java: LONG_JAVA, Python: LONG_PY } : LONG_JAVA;
    if (/coach taking/.test(p)) return {
      lesson: /LEARN/.test(p) ? { title: "Hash maps for O(1) lookups", idea: "Trade memory for speed.", recognise: ["'find a pair'", "'seen before'"], template: code, complexity: "O(n) time, O(n) space", pitfalls: ["Using the same element twice"] } : null,
      recall: /REVIEW/.test(p) ? [quiz("q1"), quiz("q2"), quiz("q3")] : [],
      problem: { title: "Two Sum (variant with a very long title to test wrapping of headings on phones)", difficulty: "Easy", statement: "Given an array of integers nums and an integer target, return indices of the two numbers such that they add up to target.",
        examples: "Input: nums = [2,7,11,15], target = 9 → Output: [0,1] because nums[0] + nums[1] == 9 and this example line is deliberately long", constraints: "2 <= nums.length <= 10^4",
        hints: ["Brute force is O(n^2)", "Store what you've seen", "Look up the complement"], solution: { approach: "One pass with a hash map.", code, complexity: "O(n)" } } };
    if (/Grade the learner/.test(p)) return { score: 8, verdict: "Solid.", strengths: ["Correct"], gaps: ["Mention duplicates"], complexity: "O(n), optimal", next: "Try 3Sum." };
    if (/Explain each of these/.test(p)) return { "2610.12572": "A plain sentence." };
    if (/summarising an AI research paper/.test(p)) return { tldr: "TLDR", key_idea: "Key idea.", how_it_works: ["a", "b"], results: "Better.", why_it_matters: "Faster.", limitations: "Costly.", read_if: "You train models.", terms: [{ term: "RL", meaning: "learning from rewards" }] };
    if (/vibe coding tip/.test(p)) return { tool: "Claude Code", title: "Plan first", body: "b", steps: ["a"], prompt: "p", pitfall: "x" };
    return {};
  }
  const sample = async (input, opts = {}) => { calls.push(["sample", input]); const t = JSON.stringify(answerFor(input)); opts.onText?.({ text: t, delta: t }); return { text: t, truncated: false }; };
  sample.json = async (input, opts = {}) => { calls.push(["json", typeof input === "string" ? input.slice(0, 120) : "turns"]); await new Promise((r) => setTimeout(r, 30)); return answerFor(input); };
  sample.limits = async () => ({ maxPromptBytes: 262144, images: { maxCount: 5, maxInputBytes: 2e7, mediaTypes: ["image/png"] }, tools: { maxCount: 10 } });

  const store = new Map(); window.__store = store;
  const snap = (path) => ({ id: path.split("/").pop(), exists: store.has(path), data: () => store.get(path), metadata: {} });
  const doc = (path) => ({ path, get: async () => snap(path), set: async (d) => { store.set(path, JSON.parse(JSON.stringify(d))); }, update: async (d) => { store.set(path, { ...(store.get(path) || {}), ...d }); }, delete: async () => { store.delete(path); } });
  const query = (path, field, dir, lim) => ({
    orderBy: (f, d) => query(path, f, d, lim), limit: (n) => query(path, field, dir, n),
    get: async () => {
      let docs = [...store.keys()].filter((k) => k.startsWith(path + "/") && k.slice(path.length + 1).split("/").length === 1).map(snap);
      if (field) docs.sort((a, b) => String(a.data()[field]).localeCompare(String(b.data()[field])) * (dir === "desc" ? -1 : 1));
      if (lim) docs = docs.slice(0, lim);
      return { docs, size: docs.length, empty: !docs.length, docChanges: () => [], metadata: {} };
    },
    doc: (id) => doc(path + "/" + id),
  });
  const db = { doc, collection: (path) => query(path) };
  const user = { id: async () => "u1", isOwner: async () => true, canEdit: async () => true, can: async () => true, me: async () => ({ id: "u1", name: "Kush" }) };
  const paper = (id, t) => ({ type: "paper", name: id, title: t, description: "An abstract that is reasonably long.", upvotes: 99, daily_papers_date: "2026-10-13", url: "https://huggingface.co/papers/" + id });
  const mcp = { callTool: async (server, tool, input) => {
    calls.push(["mcp", JSON.stringify(input)]);
    const op = input.operations[0];
    const result = op.cmd === "cat" ? { content: "Title: X\n\n" + "Body text. ".repeat(100) } : { entries: [paper("2610.12572", "DiffusionART: Efficient, Stable and Scalable Reinforcement of Diffusion Models"), paper("2610.13527", "S-Space")] };
    return { content: [], payload: { results: [{ index: 0, status: "success", result }] } };
  } };
  const caps = { sample, db, user, mcp };
  window.claude = { use: async (n) => caps[n] ?? null };
})();
