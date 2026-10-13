// Less common situations: view-only access, AI declined or busy, no claude.ai at all,
// a very young child, long text, tiny and desktop screens in dark mode.
const path = require("path");
const os = require("os");
const { launch, URL } = require("./harness");
const SHOTS = process.env.SHOTS || os.tmpdir();
const failures = [];
const expect = (c, m) => { if (!c) throw new Error(m); };

async function scenario(name, opts, fn) {
  const env = await launch(opts);
  try {
    await env.page.goto(URL);
    await fn(env.page, env);
    if (env.errors.length) failures.push(`${name}: ${env.errors.join("; ")}`);
  } catch (e) {
    failures.push(`${name}: ${e.message.split("\n")[0]}`);
    await env.page.screenshot({ path: path.join(SHOTS, `edge-FAIL-${name.replace(/\W+/g, "-")}.png`) }).catch(() => {});
  } finally { await env.browser.close(); }
}
const sampleFamily = async (p) => { await p.click("text=Look around with a sample family"); await p.waitForSelector("#tip-title"); };
const nav = async (p, label) => {
  const b = await p.$(`.bottom-nav button:has-text("${label}")`);
  if (b) return b.click();
  await p.click('.bottom-nav button:has-text("More")'); await p.click(`.menu-list button:has-text("${label}")`);
};

(async () => {
  await scenario("view-only access", { mocks: { readOnly: true } }, async (p) => {
    await sampleFamily(p);
    await p.waitForSelector(".notice.warn:has-text('view-only')", { timeout: 5000 });
    expect((await p.evaluate(() => LS.store.mode)) === "local", "did not fall back to this browser");
    await p.reload(); await p.waitForSelector("#tip-title");
    expect((await p.textContent(".child-chip")).includes("Meera"), "progress not kept in this browser");
  });

  await scenario("viewer the platform reports as view-only", { mocks: { readOnly: true, canWrite: false } }, async (p) => {
    await sampleFamily(p);
    await p.waitForSelector(".notice.warn:has-text('view-only')");
    await p.waitForTimeout(900);
    expect((await p.evaluate(() => window.__mockLog.writes)) === 0, "tried to write to the account");
    await p.reload(); await p.waitForSelector("#tip-title");
  });

  await scenario("progress from this browser carries over once access allows saving", { mocks: { readOnly: true } }, async (p) => {
    await sampleFamily(p);
    await p.waitForSelector(".notice.warn:has-text('view-only')");
    await p.evaluate(() => localStorage.setItem("__mockOverrides", JSON.stringify({ readOnly: false })));  // owner grants Contributor
    await p.reload(); await p.waitForSelector("#tip-title");
    expect((await p.textContent(".child-chip")).includes("Meera"), "progress lost");
    await p.waitForTimeout(1200);
    expect((await p.evaluate(() => LS.store.mode)) === "cloud", "not saving to the account");
    const saved = await p.evaluate(() => JSON.parse(localStorage.getItem("__mockdb") || "{}")["data/users/viewer-1/profile"]);
    expect(saved && saved.child.nickname === "Meera", "progress not copied to the account");
    expect(!(await p.$(".notice.warn:has-text('view-only')")), "view-only notice still shown");
  });

  await scenario("parent says no to the save dialog", { mocks: { saveError: "declined" } }, async (p) => {
    await sampleFamily(p);
    await nav(p, "School");
    await p.click("[data-kind=trace]");
    await p.click("[data-act=sheet-download]");
    await p.waitForTimeout(800);
    expect(!(await p.$("img.sheet-preview")) && !(await p.$(".toast")), "declining should leave everything as it was");
  });

  await scenario("AI declined", { mocks: { sampleError: "not_granted" } }, async (p) => {
    await sampleFamily(p);
    await nav(p, "Coach");
    await p.click("[data-act=coach-scenario] >> nth=0");
    await p.waitForSelector(".msg.assistant .meta:has-text('curated guide')", { timeout: 5000 });
    await p.waitForSelector(".notice.warn:has-text('turned off')");
    await nav(p, "School");
    await p.click("text=Add a school activity");
    expect(!(await p.$("button[value=ai]")), "AI button still offered after AI was declined");
    expect(await p.$("button[value=template]"), "no way to create a plan");
  });

  await scenario("AI busy", { mocks: { sampleError: "rate_limited" } }, async (p) => {
    await sampleFamily(p);
    await nav(p, "Coach");
    await p.fill("#coach-input", "My child won't sleep");
    await p.press("#coach-input", "Enter");
    await p.waitForSelector(".msg.assistant:has-text('busy')", { timeout: 5000 });
    expect((await p.textContent(".msg.assistant")).includes("Sleep and bedtime") || (await p.textContent(".msg.assistant")).includes("10 to 13 hours"), "no curated answer alongside the busy message");
    expect(await p.$("#coach-input:not([disabled])"), "input stuck disabled");
  });

  await scenario("signed out / no claude.ai", { mocks: { noClaude: true } }, async (p) => {
    await sampleFamily(p);
    expect((await p.evaluate(() => LS.store.mode)) === "local", "mode");
    await nav(p, "Coach");
    await p.waitForSelector(".notice.warn:has-text('claude.ai')");
    await p.click("[data-act=coach-scenario] >> nth=1");
    await p.waitForSelector(".msg.assistant:has-text('Screen')");
    await nav(p, "Profile & Settings");
    await p.click("text=Export my data");
    await p.waitForSelector("#export-text");
    expect(JSON.parse(await p.inputValue("#export-text")).data.profile.child.nickname === "Meera", "export text");
    expect(!(await p.$("[data-act=translate-say]")), "translate shown without AI");
    await nav(p, "School");
    await p.click("[data-kind=count]");
    await p.click("[data-act=sheet-download]");
    await p.waitForSelector("img.sheet-preview");   // no save dialog: show the picture to press and hold
    const dims = await p.$eval("img.sheet-preview", (i) => [i.naturalWidth, i.naturalHeight]);
    expect(dims[0] === 2480 && dims[1] === 3508, "picture not A4: " + dims);
    await p.click("[data-act=sheet-new]");
    expect(await p.$(".sheet-preview svg"), "new sheet didn't replace the picture");
  });

  await scenario("1-year-old by age, long names", { mocks: {} }, async (p) => {
    await p.click("text=Set up for my child");
    await p.fill("#ob-nickname", "Aaradhya-Lakshmi-Venkataraman-Sharma");
    await p.click("[data-mode=age]");
    await p.fill("#ob-years", "1"); await p.fill("#ob-months", "2");
    await p.click("button[type=submit]");
    for (let i = 0; i < 3; i++) await p.click(i === 2 ? "text=Finish" : "button[type=submit]");
    await p.waitForSelector("#tip-title");
    expect((await p.textContent(".greet p")).includes("14 months"), "age label: " + (await p.textContent(".greet p")));
    expect((await p.textContent("#tip-title")).trim() === "Talk and Walk", "very young child should get the gentle fallback");
    await p.click("text=Another idea");
    await p.waitForSelector("#tip-title");
    const o = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    expect(o <= 0, "overflow with long name: " + o);
    await p.screenshot({ path: path.join(SHOTS, "edge-young.png") });
  });

  await scenario("320px phone, every screen", { mocks: {} }, async (p) => {
    await p.setViewportSize({ width: 320, height: 640 });
    await sampleFamily(p);
    for (const r of ["today", "explore", "coach", "school", "habits", "plans", "growth", "resources", "profile"]) {
      await p.evaluate((r) => LS.app.go(r), r);
      const o = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      expect(o <= 0, `overflow on ${r}: ${o}px`);
    }
    await p.evaluate(() => LS.app.go("school"));
    await p.click(".act-card"); await p.waitForSelector("text=6. Checklist");
    const o = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    expect(o <= 0, "overflow on assignment: " + o);
  });

  await scenario("desktop dark mode", { mobile: false, dark: true, mocks: {} }, async (p) => {
    await sampleFamily(p);
    await p.screenshot({ path: path.join(SHOTS, "edge-desktop-dark.png") });
    await p.click('.sidebar button:has-text("Learning Plans")');
    await p.screenshot({ path: path.join(SHOTS, "edge-desktop-plans.png") });
    await p.click('.sidebar button:has-text("Habits")');
    await p.screenshot({ path: path.join(SHOTS, "edge-desktop-habits.png") });
  });

  console.log(JSON.stringify({ failures }, null, 1));
  process.exit(failures.length ? 1 : 0);
})();
