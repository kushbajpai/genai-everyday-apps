// Feedback: rating parts of the app, overall rating, comment, editing, the owner's summary,
// and parents whose access can't save feedback (they copy it instead).
const path = require("path");
const os = require("os");
const { launch, URL } = require("./harness");
const SHOTS = process.env.SHOTS || os.tmpdir();
const failures = [];
const expect = (c, m) => { if (!c) throw new Error(m); };

async function scenario(name, opts, fn) {
  const env = await launch(opts);
  try {
    // Two other parents have already sent feedback.
    await env.page.addInitScript(() => {
      if (localStorage.getItem("__seeded")) return;
      localStorage.setItem("__seeded", "1");
      localStorage.setItem("__mockdb", JSON.stringify({
        "feedback/parent-a": { overall: 5, parts: { today: 5, coach: 4 }, comment: "Love the daily ideas!", at: "2026-10-10T10:00:00Z" },
        "feedback/parent-b": { overall: 3, parts: { today: 4, school: 2 }, comment: "School section confused me.", at: "2026-10-11T10:00:00Z" },
      }));
    });
    await env.page.goto(URL);
    await env.page.click("text=Look around with a sample family");
    await env.page.waitForSelector("#tip-title");
    await env.page.click('.bottom-nav button:has-text("More")');
    await env.page.click('.menu-list button:has-text("Feedback")');
    await env.page.waitForSelector('h1:has-text("Feedback")');
    await env.page.waitForSelector(".fb-parts, h2:has-text('Thank you')");
    await fn(env.page);
    if (env.errors.length) failures.push(`${name}: ${env.errors.join("; ")}`);
  } catch (e) {
    failures.push(`${name}: ${e.message.split("\n")[0]}`);
    await env.page.screenshot({ path: path.join(SHOTS, `fb-FAIL-${name.replace(/\W+/g, "-")}.png`), fullPage: true }).catch(() => {});
  } finally { await env.browser.close(); }
}
const mockDb = (p) => p.evaluate(() => JSON.parse(localStorage.getItem("__mockdb") || "{}"));

(async () => {
  await scenario("owner: send, see summary, edit", {}, async (p) => {
    expect((await p.$$(".fb-part")).length === 8, "not 8 parts to rate");
    await p.fill("#fb-comment", "Coach answers are really practical.");
    await p.click('button[type=submit]:has-text("Send feedback")');
    await p.waitForSelector(".notice.warn:has-text('overall rating')");
    expect((await p.inputValue("#fb-comment")) === "Coach answers are really practical.", "comment lost after error");
    await p.click('[data-act=fb-star][data-part=overall][data-value="4"]');
    await p.click('[data-act=fb-star][data-part=today][data-value="5"]');
    await p.click('[data-act=fb-star][data-part=coach][data-value="3"]');
    await p.click('[data-act=fb-star][data-part=coach][data-value="3"]');   // tap again clears
    expect(!(await p.$('[data-act=fb-notused][data-part=coach]')), "tapping the same star again should clear it");
    await p.click('[data-act=fb-star][data-part=coach][data-value="5"]');
    await p.click('[data-act=fb-star][data-part=school][data-value="2"]');
    await p.click('[data-act=fb-notused][data-part=school]');
    expect((await p.inputValue("#fb-comment")) === "Coach answers are really practical.", "comment lost while rating");
    await p.screenshot({ path: path.join(SHOTS, "fb-form.png"), fullPage: true });
    expect(await p.$("text=will see your feedback with your name"), "parents aren't told their name is shown");
    await p.click('button[type=submit]:has-text("Send feedback")');
    await p.waitForSelector("h2:has-text('Thank you')");
    const saved = (await mockDb(p))["feedback/viewer-1"];
    expect(saved && saved.overall === 4 && saved.parts.today === 5 && saved.parts.coach === 5 && !saved.parts.school && saved.comment.includes("practical"), "not saved: " + JSON.stringify(saved));
    expect(!JSON.stringify(saved).includes("Meera"), "feedback should not include the child's name");
    await p.waitForSelector("h2:has-text('Feedback from parents')");
    await p.waitForSelector(".tile:has-text('3') >> text=parents responded");
    expect((await p.textContent(".grid-tiles .tile b")).trim() === "4.0", "average should be (5+3+4)/3 = 4.0, got " + (await p.textContent(".grid-tiles .tile b")));
    for (const c of ["Love the daily ideas!", "School section confused me.", "Coach answers are really practical."]) expect(await p.$(`text=${c}`), "comment missing: " + c);
    // Who sent each response (names come from claude.ai; parent-b's name isn't shared with the owner).
    for (const who of ["Asha Rao", "asha@example.com", "Kush", "Name not shared"]) expect(await p.$(`.why >> text=${who}`), "sender missing: " + who);
    expect(!JSON.stringify((await mockDb(p))["feedback/viewer-1"]).includes("Kush"), "the sender's name must not be stored with the feedback");
    // Spreadsheet download.
    await p.click("[data-act=fb-csv]");
    await p.waitForFunction(() => window.__lastSaved);
    const csv = await p.evaluate(() => window.__lastSaved);
    const name = await p.evaluate(() => window.__mockLog.saves.at(-1).filename);
    expect(/^littlesteps-feedback-\d{4}-\d{2}-\d{2}\.csv$/.test(name), "file name " + name);
    const lines = csv.replace(/^\ufeff/, "").trim().split("\r\n");
    expect(lines[0].startsWith("Sent on,Name,Email,Overall (1-5),Today's activity"), "header: " + lines[0]);
    expect(lines.length === 4, "expected 3 responses, got " + (lines.length - 1));
    expect(lines.some((l) => l.includes("Asha Rao,asha@example.com,5,5,,4")), "Asha's row: " + lines.join(" | "));
    expect(lines.some((l) => l.startsWith("2026-10-11,Name not shared,,3")), "unnamed row: " + lines.join(" | "));
    await p.screenshot({ path: path.join(SHOTS, "fb-owner.png"), fullPage: true });
    await p.click("[data-act=fb-edit]");
    expect((await p.getAttribute('[data-act=fb-star][data-part=overall][data-value="4"]', "aria-pressed")) === "true", "edit didn't load previous ratings");
    await p.click('[data-act=fb-star][data-part=overall][data-value="5"]');
    await p.click('button[type=submit]:has-text("Update feedback")');
    await p.waitForSelector("h2:has-text('Thank you')");
    expect((await mockDb(p))["feedback/viewer-1"].overall === 5, "update not saved");
    await p.waitForFunction(() => document.querySelector(".grid-tiles .tile b")?.textContent.trim() === "4.3");
    await p.reload(); await p.waitForSelector("h2:has-text('Thank you')");
    // Deleting all data also deletes the feedback.
    await p.evaluate(() => LS.app.go("profile"));
    await p.click("[data-act=delete-ask]"); await p.click("[data-act=delete-confirm]");
    await p.waitForSelector("text=Set up for my child");
    expect(!(await mockDb(p))["feedback/viewer-1"], "feedback not deleted with everything else");
  });

  await scenario("other parents don't see the summary", { mocks: { notOwner: true } }, async (p) => {
    await p.click('[data-act=fb-star][data-part=overall][data-value="5"]');
    await p.click('button[type=submit]:has-text("Send feedback")');
    await p.waitForSelector("h2:has-text('Thank you')");
    await p.waitForTimeout(500);
    expect(!(await p.$("h2:has-text('Feedback from parents')")), "summary shown to a parent who isn't the owner");
    expect(!(await p.$("text=School section confused me.")), "another parent's comment visible");
    expect(!(await p.$("[data-act=fb-csv]")), "download offered to a parent who isn't the owner");
    await p.evaluate(() => LS.app.H["fb-csv"]());   // even calling the action directly does nothing
    await p.waitForTimeout(300);
    expect(!(await p.evaluate(() => window.__lastSaved)), "a non-owner could download the spreadsheet");
  });

  await scenario("view-only parent copies feedback instead", { mocks: { readOnly: true, canWrite: false } }, async (p) => {
    await p.click('[data-act=fb-star][data-part=overall][data-value="2"]');
    await p.click('[data-act=fb-star][data-part=explore][data-value="4"]');
    await p.fill("#fb-comment", "Hard to find bedtime ideas");
    await p.click('button[type=submit]:has-text("Send feedback")');
    await p.waitForSelector("text=Copy feedback");
    const txt = await p.inputValue("#fb-text");
    expect(txt.includes("Overall: ★★☆☆☆ (2/5)") && txt.includes("Explore library: ★★★★☆") && txt.includes("Hard to find bedtime ideas"), "copy text: " + txt);
    await p.click("text=Copy feedback");
    await p.waitForSelector(".toast");
    await p.reload(); await p.waitForSelector("text=Copy feedback");
  });

  await scenario("phone width and dark mode", { dark: true }, async (p) => {
    await p.setViewportSize({ width: 320, height: 700 });
    const o = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    expect(o <= 0, "overflow " + o);
    await p.screenshot({ path: path.join(SHOTS, "fb-dark-320.png"), fullPage: true });
  });

  console.log(JSON.stringify({ failures }, null, 1));
  process.exit(failures.length ? 1 : 0);
})();
