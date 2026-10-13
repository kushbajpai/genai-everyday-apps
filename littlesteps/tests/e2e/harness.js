// Test harness that stands in for the claude.ai viewer: a private document store (kept in
// localStorage so it survives reloads), a streaming `sample`, `sample.json`, `downloads` and `user`.
// Options are passed to the page as window.__mock before any app script runs.
const { chromium } = require(process.env.PW || "playwright");

const URL = process.env.URL || "http://localhost:8000/_local.html";

function installMocks(opts) {
  try { Object.assign(opts, JSON.parse(localStorage.getItem("__mockOverrides") || "{}")); } catch (e) { /* storage blocked */ }
  window.__mock = opts;
  window.__mockLog = { samples: [], saves: [], writes: 0 };
  if (opts.noClaude) return;
  const KEY = "__mockdb";
  const load = () => JSON.parse(localStorage.getItem(KEY) || "{}");
  const persist = (d) => localStorage.setItem(KEY, JSON.stringify(d));
  const err = (code) => Object.assign(new Error(code), { code });
  const doc = (path) => ({
    path,
    async get() { const d = load(); return { id: path.split("/").pop(), exists: path in d, data: () => d[path], metadata: {} }; },
    async set(body) { if (opts.readOnly) throw err("invalid_argument"); const d = load(); d[path] = JSON.parse(JSON.stringify(body)); persist(d); window.__mockLog.writes++; },
    async delete() { if (opts.readOnly) throw err("invalid_argument"); const d = load(); delete d[path]; persist(d); },
  });
  // Mirrors the published access rules: everyone's feedback is readable only by the owner.
  const collection = (cpath) => ({
    async get() {
      if (cpath === "feedback" && opts.notOwner) return { docs: [], size: 0, empty: true };
      const d = load(), depth = cpath.split("/").length + 1;
      const docs = Object.keys(d).filter((k) => k.startsWith(cpath + "/") && k.split("/").length === depth).map((k) => ({ id: k.split("/").pop(), exists: true, data: () => d[k] }));
      return { docs, size: docs.length, empty: !docs.length };
    },
  });
  const db = { doc, collection };
  const PEOPLE = { "viewer-1": { name: "Kush", email: "kush@example.com" }, "parent-a": { name: "Asha Rao", email: "asha@example.com" }, "parent-b": { name: "", email: null } };
  const user = {
    id: async () => "viewer-1",
    isOwner: async () => !opts.readOnly && !opts.notOwner,
    can: async () => (opts.readOnly ? opts.canWrite ?? null : true),
    profiles: async (ids) => Object.fromEntries([].concat(ids).map((id) => [id, { id, name: (PEOPLE[id] || {}).name || "", email: (PEOPLE[id] || {}).email || null, avatarUrl: "", color: "#888", isMe: id === "viewer-1", guest: false }])),
  };
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const sample = async (input, o = {}) => {
    window.__mockLog.samples.push(input);
    if (opts.sampleError) { await wait(200); throw { code: opts.sampleError, message: opts.sampleError }; }
    const words = (opts.answer || "### What may be happening\nThis is common at this age.\n\n### What to do right now\n- Stay calm\n- Name the feeling\n\n### When to seek more support\nTalk to your paediatrician if it continues.").split(" ");
    let text = "";
    for (const w of words) {
      if (o.signal && o.signal.aborted) throw { code: "cancelled", message: "cancelled", text };
      await wait(opts.wordDelay ?? 60);
      text += (text ? " " : "") + w;
      o.onText && o.onText({ text, delta: w });
    }
    await wait(150);
    return { text, truncated: false, modelTierApplied: "default" };
  };
  sample.limits = async () => ({ maxPromptBytes: 262144, images: { maxCount: 4, maxInputBytes: 20e6, mediaTypes: ["image/jpeg", "image/png"] } });
  sample.json = async (input, o = {}) => {
    window.__mockLog.samples.push(input);
    await wait(300);
    if (opts.jsonError) throw { code: opts.jsonError, message: opts.jsonError };
    if (/Translate/.test(input)) return ["हिंदी वाक्य एक", "हिंदी वाक्य दो", "हिंदी वाक्य तीन"];
    return opts.extraction || { title: "Leaf collage", subject: "Art", type: "craft", dueDate: "2099-01-05", schoolExpects: "Make a collage with dry leaves on A4 sheet.", materials: ["Dry leaves", "A4 sheet", "Glue"], parentPrep: ["Collect leaves on a walk"], childCan: ["Arrange leaves", "Stick them"], parentHelp: ["Pressing leaves flat"], childExplanation: "We will make a picture with leaves!", steps: ["Collect leaves", "Arrange", "Glue"], ideas: ["Make a leaf animal"] };
  };
  const downloads = { save: async (r) => {
    if (opts.saveError) throw { code: opts.saveError, message: opts.saveError };
    window.__mockLog.saves.push({ filename: r.filename, size: typeof r.data === "string" ? r.data.length : r.data.size });
    window.__lastSaved = r.data;
    return { status: "saved" };
  } };
  const caps = { db, user, sample: opts.noSample ? null : sample, downloads: opts.noDownloads ? null : downloads };
  window.claude = { use: async (name) => (name in caps ? caps[name] : null) };
}

async function launch({ mobile = true, mocks = {}, dark = false } = {}) {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: mobile ? { width: 390, height: 844 } : { width: 1280, height: 900 }, colorScheme: dark ? "dark" : "light" });
  await ctx.grantPermissions(["clipboard-read", "clipboard-write"]).catch(() => {});
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push("PAGEERR " + e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push("console: " + m.text()); });
  await page.addInitScript(installMocks, mocks);
  return { browser, ctx, page, errors };
}

module.exports = { launch, URL };
