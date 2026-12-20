import { createRequire } from "module"; const { chromium } = createRequire("/opt/node22/lib/node_modules/")("playwright");
import fs from "fs";
const SRC = process.argv[2], OUT = process.argv[3] || ".";
const body = fs.readFileSync(SRC, "utf8");
const html = `<!doctype html><html><head><meta charset=utf8><meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover"><style>:root{color-scheme:light}body{margin:0;font:14px system-ui}img{max-width:100%}[hidden]{display:none!important}</style></head><body>${body}</body></html>`;
fs.writeFileSync(OUT + "/page.html", html);
const results = []; const ok = (name, pass, info = "") => results.push(`${pass ? "PASS" : "FAIL"}  ${name}${info ? "  — " + info : ""}`);
const browser = await chromium.launch();
for (const [width, legacy] of [[390, false], [1280, true], [360, false]]) {
  const ctx = await browser.newContext({ viewport: { width, height: 900 } });
  const page = await ctx.newPage();
  page.setDefaultTimeout(4000);
  await page.route(/fonts\.(googleapis|gstatic)\.com/, (r) => r.abort());
  const errors = []; page.on("pageerror", (e) => errors.push(e.message)); page.on("console", (m) => { if (m.type() === "error" && !/fonts\.g|ERR_|net::/.test(m.text())) errors.push(m.text()); });
  if (legacy) await page.addInitScript(() => { window.__legacy = true; });
  await page.addInitScript({ path: new URL("./mock.js", import.meta.url).pathname });
  await page.goto("file://" + OUT + "/page.html", { waitUntil: "domcontentloaded" });
  await page.waitForTimeout(500);
  const overflow = async (label) => {
    const r = await page.evaluate(() => {
      const vw = document.documentElement.clientWidth, wide = [];
      for (const e of document.querySelectorAll("body *")) {
        const b = e.getBoundingClientRect();
        if (b.width && b.right > vw + 1 && !e.closest("pre, .tablewrap")) wide.push(`${e.tagName.toLowerCase()}.${e.className || ""}#${e.id || ""} right=${Math.round(b.right)}`);
      }
      return { sw: document.documentElement.scrollWidth, vw, wide: wide.slice(0, 6) };
    });
    ok(`[${width}px] no horizontal overflow: ${label}`, r.sw <= r.vw && !r.wide.length, r.sw > r.vw || r.wide.length ? `scrollWidth ${r.sw} > ${r.vw}; ${r.wide.join(" | ")}` : "");
  };
  try {
  // Setup → plan
  await page.click("#saveSetup"); await page.waitForTimeout(600);
  ok(`[${width}px] plan generated`, await page.locator("#tipCard h3").innerText() === "Lead with the answer");
  await overflow("after plan");
  // Learn tab with Java code
  await page.locator("#learnCard .tab", { hasText: "Java" }).click(); await overflow("Java lesson tab");
  // Mastery DSA
  await page.locator("#masteryCard button", { hasText: "Start lesson" }).click(); await page.waitForTimeout(400);
  ok(`[${width}px] DSA lesson shown`, await page.locator("#masteryCard .lesson").count() === 1);
  await overflow("DSA lesson");
  if (width === 390) await page.locator("#masteryCard").screenshot({ path: OUT + `/dsa-${width}.png` });
  const before = await page.locator("#masteryCard .lesson pre").first().innerText();
  await page.locator("#masteryCard .chip", { hasText: "Python" }).click(); await page.waitForTimeout(500);
  const after = await page.locator("#masteryCard .lesson pre").first().innerText();
  ok(`[${width}px${legacy ? " legacy" : ""}] language toggle changes lesson template to Python`, /def two_sum/.test(after) && after !== before, `template starts: ${after.slice(0, 30)}`);
  await page.locator("#masteryCard .solution summary").click();
  const sol = await page.locator("#masteryCard .solution pre").first().innerText().catch(() => "");
  // and back to Java
  await page.locator("#masteryCard .chip", { hasText: "Java" }).click(); await page.waitForTimeout(300);
  const back = await page.locator("#masteryCard .lesson pre").first().innerText();
  ok(`[${width}px] toggle back to Java`, /public int\[\] twoSum/.test(back));
  await page.locator("#masteryCard .chip", { hasText: "Python" }).click(); await page.waitForTimeout(500);
  ok(`[${width}px${legacy ? " legacy" : ""}] language toggle changes reference solution to Python`, /def two_sum/.test(sol), `solution starts: ${sol.slice(0, 30)}`);
  // Hints, answer, grade
  await page.locator("#masteryCard button", { hasText: "Show hint 1" }).click();
  await page.fill("#masteryAnswer-dsa", "Use a hash map of value to index; one pass; O(n) time and space.");
  await page.locator("#masteryCard button", { hasText: "Submit to coach" }).click(); await page.waitForTimeout(500);
  ok(`[${width}px] DSA graded, capped at 6 after viewing solution first`, (await page.locator("#masteryCard .gscore").innerText()) === "6/10" && (await page.locator("#masteryCard .gradebox").innerText()).includes("Capped at 6"));
  const lvl = await page.evaluate(() => mastery.tracks[0].topics[0]);
  ok(`[${width}px] topic progress updated`, lvl.level === 1 && lvl.attempts === 1 && !!lvl.due, JSON.stringify({ level: lvl.level, due: lvl.due }));
  await overflow("DSA graded");
  // SD tab
  await page.locator("#masteryCard .tab", { hasText: "System design" }).click();
  await page.locator("#masteryCard button", { hasText: "Start lesson" }).click(); await page.waitForTimeout(400);
  await overflow("System design lesson");
  if (width === 390) await page.locator("#masteryCard").screenshot({ path: OUT + `/sd-${width}.png` });
  // Syllabus editor
  await page.locator("#masteryCard button", { hasText: "Edit syllabus" }).click();
  await overflow("syllabus editor");
  const n0 = await page.locator("#masteryCard .sylrow").count();
  await page.fill('#masteryCard input[aria-label="New topic"]', "Monotonic queue"); await page.locator("#masteryCard button", { hasText: "Add topic" }).click();
  ok(`[${width}px] add topic`, (await page.locator("#masteryCard .sylrow").count()) === n0 + 1);
  await page.locator('#masteryCard button[aria-label^="Remove"]').first().click();
  ok(`[${width}px] remove topic`, (await page.locator("#masteryCard .sylrow").count()) === n0);
  await page.locator("#masteryCard button", { hasText: "Done editing" }).click();
  // Map
  await page.locator("#masteryCard summary", { hasText: "map" }).click(); await overflow("mastery map");
  // Brain games
  for (let i = 0; i < 7; i++) {
    const name = await page.locator("#brainCard h3").innerText();
    await page.locator("#brainCard button", { hasText: "Start" }).click(); await page.waitForTimeout(1500);
    await overflow(`brain game ${name}`);
    await page.locator("#brainCard button", { hasText: /Try another|Restart/ }).first().click().catch(() => {});
    if (await page.locator("#brainCard button", { hasText: "Try another game" }).count()) await page.locator("#brainCard button", { hasText: "Try another game" }).click();
    else { await page.evaluate(() => { stopGame(); gameIdx = (gameIdx + 1) % GAMES.length; renderBrain(); }); }
  }
  // Papers
  await page.waitForTimeout(300);
  await page.locator("#newsCard button", { hasText: "Summarise" }).first().click(); await page.waitForTimeout(500);
  ok(`[${width}px] paper summary shown`, (await page.locator("#newsCard .digest").count()) === 1);
  await overflow("paper summary");
  // Persistence
  const saved = await page.evaluate(() => [...window.__store.keys()]);
  ok(`[${width}px] mastery + day saved`, saved.some((k) => k.endsWith("meta/mastery")) && saved.some((k) => /days\/\d{4}/.test(k)), saved.join(", "));
  ok(`[${width}px] no JS errors`, !errors.length, errors.slice(0, 3).join(" | "));
  if (width === 390) await page.screenshot({ path: OUT + `/full-${width}.png`, fullPage: true });
  } catch (e) { ok(`[${width}px] test run aborted`, false, e.message.split("\n")[0]); ok(`[${width}px] JS errors so far`, !errors.length, errors.slice(0, 3).join(" | ")); }
  await ctx.close();
}
await browser.close();
console.log(results.join("\n"));
