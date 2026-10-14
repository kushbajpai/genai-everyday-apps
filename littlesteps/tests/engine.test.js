// Run with: npm test  (from the littlesteps folder) — uses Node's built-in test runner.
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

for (const f of ["config.js", "content/activities.js", "content/library.js", "content/guides.js", "engine.js", "safety.js"]) require(path.join(__dirname, "../web/js", f));
const LS = globalThis.LS;
const E = LS.engine, U = LS.util;

const profile = (over = {}) => ({ child: { nickname: "Test", dob: "2022-06-15", interests: ["animals"], duration: 10, ...over }, goals: [] });

test("library has at least 50 published activities and passes editorial checks", () => {
  assert.ok(LS.ACTIVITIES.filter((a) => a.published).length >= 50);
  assert.deepEqual(E.validateContent(LS.ACTIVITIES), []);
});

test("every category has at least five activities", () => {
  for (const c of LS.CATEGORIES) assert.ok(LS.ACTIVITIES.filter((a) => a.category === c.id).length >= 5, c.id);
});

test("validator catches missing fields, duplicates, unsafe wording and missing safety notes", () => {
  const good = LS.ACTIVITIES[0];
  const bad = [
    { ...good, id: "x1", title: "Water Play", safety: "", materials: ["A bucket of water"] },
    { ...good, id: "x1", title: "Something new", steps: ["Slap the table", "two", "three"] },
    { ...good, id: "x3", title: good.title },
    { ...good, id: "x4", title: "Missing why", why: "" },
  ];
  const report = E.validateContent(bad.concat([good]));
  const issues = report.flatMap((r) => r.issues).join(" | ");
  assert.match(issues, /no safety note/);
  assert.match(issues, /duplicate id/);
  assert.match(issues, /unsafe or punitive/);
  assert.match(issues, /duplicate title/);
  assert.match(issues, /missing why/);
});

test("age in months from date of birth and from a recorded age", () => {
  assert.equal(E.ageInMonths({ dob: "2022-06-15" }, "2026-06-14"), 47);
  assert.equal(E.ageInMonths({ dob: "2022-06-15" }, "2026-06-15"), 48);
  assert.equal(E.ageInMonths({ ageMonths: 50, ageRecorded: "2026-01-10" }, "2026-04-10"), 53);
  assert.equal(E.ageLabel(49), "4 years 1 month");
  assert.equal(E.ageLabel(18), "18 months");
});

test("recommendation respects age range and preferred duration", () => {
  for (const dob of ["2024-01-01", "2022-06-15", "2019-01-01"]) {
    const p = profile({ dob });
    const months = E.ageInMonths(p.child, "2026-10-12");
    for (let i = 0; i < 7; i++) {
      const key = U.addDays("2026-10-12", i);
      const r = E.recommend(LS.ACTIVITIES, p, {}, key);
      assert.equal(r.fallback, false);
      assert.ok(months >= r.activity.ageMin - 3 && months <= r.activity.ageMax + 3, `${r.activity.id} for ${months}m`);
      assert.ok(r.activity.duration <= 15, r.activity.id);
    }
  }
});

test("recommendation is stable for a day and avoids recently completed activities", () => {
  const p = profile();
  const a = E.recommend(LS.ACTIVITIES, p, {}, "2026-10-12").activity;
  assert.equal(E.recommend(LS.ACTIVITIES, p, {}, "2026-10-12").activity.id, a.id);
  const journal = { completions: [{ activityId: a.id, date: "2026-10-11" }], daily: {} };
  assert.notEqual(E.recommend(LS.ACTIVITIES, p, journal, "2026-10-12").activity.id, a.id);
});

test("recommendation follows the day's theme and an explicit category or shorter duration", () => {
  const p = profile();
  const monday = E.recommend(LS.ACTIVITIES, p, {}, "2026-10-12"); // a Monday
  assert.equal(monday.theme.category, "cognitive");
  assert.equal(E.recommend(LS.ACTIVITIES, p, {}, "2026-10-12", { category: "habits" }).activity.category, "habits");
  assert.ok(E.recommend(LS.ACTIVITIES, p, {}, "2026-10-12", { maxDuration: 5 }).activity.duration <= 5);
});

test("falls back to a safe default when nothing matches", () => {
  const r = E.recommend([], profile(), {}, "2026-10-12");
  assert.equal(r.fallback, true);
  assert.equal(r.activity.id, LS.FALLBACK_ACTIVITY.id);
});

test("7-day and 30-day plans have the right shape, progress gently and include weekly reviews", () => {
  const p = profile();
  for (const g of LS.PLAN_GOALS) {
    const plan = E.buildPlan(LS.ACTIVITIES, g.id, p, 7, "2026-10-12");
    assert.equal(plan.days.length, 7);
    assert.equal(plan.days[6].date, "2026-10-18");
    const diffs = plan.days.filter((d) => !d.revisit).map((d) => LS.ACTIVITIES.find((a) => a.id === d.activityId).difficulty);
    for (let i = 1; i < diffs.length; i++) assert.ok(diffs[i] >= diffs[i - 1], `${g.id} difficulty order`);
    assert.ok(plan.days[6].review);
  }
  const long = E.buildPlan(LS.ACTIVITIES, "communication", p, 30, "2026-10-12");
  assert.equal(long.days.length, 30);
  assert.deepEqual(long.days.filter((d) => d.review).map((d) => d.day), [7, 14, 21, 28]);
});

test("plan adjusts the next day after 'too hard' or 'too easy' feedback and keeps history", () => {
  const p = profile();
  let plan = E.buildPlan(LS.ACTIVITIES, "problem-solving", p, 7, "2026-10-12");
  plan.days[0].status = "done";
  const harder = E.adjustPlan(plan, LS.ACTIVITIES, p, 1, "easy");
  const d0 = LS.ACTIVITIES.find((a) => a.id === plan.days[0].activityId).difficulty;
  const nextHard = LS.ACTIVITIES.find((a) => a.id === harder.days[1].activityId).difficulty;
  assert.ok(nextHard >= d0);
  assert.equal(harder.days[0].fit, "easy");
  assert.equal(harder.days[1].version, "harder");
  const gentler = E.adjustPlan(plan, LS.ACTIVITIES, p, 1, "hard");
  const before = LS.ACTIVITIES.find((a) => a.id === plan.days[1].activityId).difficulty;
  assert.ok(LS.ACTIVITIES.find((a) => a.id === gentler.days[1].activityId).difficulty <= before);
  assert.equal(gentler.days[1].version, "easier");
  // Never schedules an activity that's already elsewhere in the plan.
  const ids = gentler.days.map((d) => d.activityId);
  assert.equal(new Set(ids).size, ids.length);
  // Pause and resume moves only pending days.
  plan.days[1].status = "skipped";
  const resumed = E.resumePlan({ ...plan, paused: true }, "2026-11-01");
  assert.equal(resumed.paused, false);
  assert.equal(resumed.days[0].date, "2026-10-12");
  assert.equal(resumed.days[2].date, "2026-11-01");
});

test("current plan day is the first pending day that's due", () => {
  const plan = E.buildPlan(LS.ACTIVITIES, "bedtime", profile(), 7, "2026-10-12");
  plan.days[0].status = "done";
  assert.equal(E.currentPlanDay(plan, "2026-10-14").day, 2);
  plan.days.forEach((d) => (d.status = "done"));
  assert.equal(E.currentPlanDay(plan, "2026-10-14"), null);
});

test("progress summary counts activities by area without scoring the child", () => {
  const journal = { completions: [
    { activityId: "lang-rhyme-basket", date: "2026-10-12", engagement: "loved" },
    { activityId: "phy-balloon", date: "2026-10-13", engagement: "ok" },
    { activityId: "lang-story-stones", date: "2026-09-01", engagement: "loved", reflection: "Great story" },
  ] };
  const habits = { logs: { "2026-10-12": ["brush"], "2026-10-13": ["brush", "water"] } };
  const s = E.summarizeProgress(LS.ACTIVITIES, journal, habits, null, "2026-10-14");
  assert.equal(s.total, 3);
  assert.equal(s.thisWeek, 2);
  assert.equal(s.byCategory.language, 2);
  assert.equal(s.explored, 2);
  assert.equal(s.habitDaysThisWeek, 2);
  assert.ok(s.favorites.includes("storytelling") || s.favorites.includes("rhyming"));
  assert.equal(s.reflections[0].text, "Great story");
  assert.ok(!("score" in s) && !("iq" in s));
});

test("escapeHtml and mdLite never pass through raw HTML", () => {
  assert.equal(U.escapeHtml(`<img src=x onerror="a">`), "&lt;img src=x onerror=&quot;a&quot;&gt;");
  const html = U.mdLite(`### Title <script>alert(1)</script>\n- **bold** <b>x</b>\n1. one\n[link](javascript:alert(1))`);
  assert.ok(!html.includes("<script>"));
  assert.ok(!html.includes("<b>x"));
  assert.ok(html.includes("<h4>Title &lt;script&gt;"));
  assert.ok(html.includes("<strong>bold</strong>"));
  assert.ok(html.includes("<ol><li>one</li></ol>"));
  assert.ok(!html.includes("<a"));
});

test("assignment templates cover every type with a full checklist", () => {
  for (const t of E.ASSIGNMENT_TYPES) {
    const a = E.assignmentTemplate(t.id, "Leaf collage");
    for (const k of ["materials", "parentPrep", "childCan", "parentHelp"]) assert.ok(a[k].length > 0, `${t.id}.${k}`);
    assert.ok(a.childExplanation.length > 10);
    assert.ok(a.checklist.every((c) => c.done === false && c.text));
  }
});

test("AI-extracted assignments are sanitized to the known shape", () => {
  const x = E.sanitizeAssignment({ title: "<b>Hi</b>".repeat(100), type: "hack", dueDate: "tomorrow", materials: ["a", 5, null, {}], extra: "drop me", childCan: "not an array" });
  assert.equal(x.type, "other");
  assert.equal(x.dueDate, "");
  assert.ok(x.title.length <= 120);
  assert.deepEqual(x.materials, ["a", "5", "[object Object]"]);
  assert.deepEqual(x.childCan, []);
  assert.ok(!("extra" in x));
  assert.equal(E.sanitizeAssignment(null).title, "School activity");
});

test("each new practice sheet is different, and the same seed redraws the same sheet", () => {
  for (const k of ["count", "trace", "pattern", "colour"]) {
    // Sheets vary from seed to seed (the app also retries so "Make a new one" always changes).
    const sheets = new Set("abcdefghij".split("").map((seed) => E.practiceSheet(k, seed, "Chiku")));
    assert.ok(sheets.size >= 9, k);
    assert.equal(E.practiceSheet(k, "a", "x"), E.practiceSheet(k, "a", "x"));
  }
});

test("practice sheets keep A4 proportions and the picture is A4 at 300 dpi", () => {
  const spec = E.practiceSpec("count", "s", "");
  assert.ok(Math.abs(spec.h / spec.w - 297 / 210) < 0.002);
  assert.deepEqual(E.A4_PRINT, { width: 2480, height: 3508, dpi: 300 });
  assert.ok(Math.abs(E.A4_PRINT.width / 300 * 25.4 - 210) < 0.5 && Math.abs(E.A4_PRINT.height / 300 * 25.4 - 297) < 0.5);
});

test("print resolution is written into the PNG correctly", () => {
  const zlib = require("node:zlib");
  const chunk = (type, data) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const body = Buffer.concat([Buffer.from(type), data]);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(zlib.crc32(body));
    return Buffer.concat([len, body, crc]);
  };
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(1, 0); ihdr.writeUInt32BE(1, 4); ihdr[8] = 8; ihdr[9] = 0;
  const png = Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("IDAT", zlib.deflateSync(Buffer.from([0, 255]))), chunk("IEND", Buffer.alloc(0))]);
  const out = Buffer.from(E.pngWithDpi(png, 300));
  assert.equal(out.length, png.length + 21);
  assert.equal(out.toString("latin1", 37, 41), "pHYs");
  assert.equal(out.readUInt32BE(41), 11811); // 300 dpi in pixels per metre
  assert.equal(out.readUInt32BE(50), zlib.crc32(out.subarray(37, 50))); // checksum over type + 9 data bytes
  assert.equal(out.toString("latin1", 58, 62), "IDAT"); // original chunks follow untouched
  assert.throws(() => E.pngWithDpi(Buffer.from("not a png at all, definitely not one"), 300));
});

test("practice sheets are valid SVG and escape the child's name", () => {
  for (const k of ["count", "trace", "pattern", "colour"]) {
    const svg = E.practiceSheet(k, "seed", "<Chiku>");
    assert.ok(svg.startsWith("<svg") && svg.endsWith("</svg>"));
    assert.ok(svg.includes("&lt;Chiku&gt;") && !svg.includes("<Chiku>"));
  }
});

test("week keys start on Monday and habit logs are trimmed", () => {
  const w = U.weekKeys("2026-10-15");
  assert.deepEqual([w[0], w[6]], ["2026-10-12", "2026-10-18"]);
  const logs = U.trimLogs({ "2025-01-01": ["a"], "2026-10-01": ["b"] }, 180, "2026-10-12");
  assert.deepEqual(Object.keys(logs), ["2026-10-01"]);
});

test("dates read naturally, with the year only when it differs", () => {
  const now = new Date(2026, 9, 12);
  assert.equal(U.formatDate("2026-01-05", now), "5 Jan");
  assert.equal(U.formatDate("2099-01-05", now), "5 Jan 2099");
  assert.equal(U.formatDate("", now), "");
});

test("feedback is cleaned and summarised for the owner", () => {
  const clean = E.sanitizeFeedback({ overall: 9, parts: { today: 5, coach: 0, nope: 4, school: 2.5 }, comment: "x".repeat(2000), extra: 1 });
  assert.equal(clean.overall, null);
  assert.deepEqual(clean.parts, { today: 5 });
  assert.equal(clean.comment.length, 1000);
  assert.ok(!("extra" in clean));
  const sum = E.summarizeFeedback([
    { overall: 5, parts: { today: 5 }, comment: "Great", at: "2026-10-01" },
    { overall: 2, parts: { today: 3, coach: 4 }, comment: "", at: "2026-10-02" },
    { overall: 0, parts: { today: 1 } }, // no overall rating: ignored
  ]);
  assert.equal(sum.count, 2);
  assert.equal(sum.overall, 3.5);
  assert.deepEqual(sum.parts.find((p) => p.id === "today"), { id: "today", name: "Today's activity", avg: 4, count: 2 });
  assert.equal(sum.parts.find((p) => p.id === "school").avg, null);
  assert.deepEqual(sum.comments.map((c) => c.comment), ["Great"]);
  assert.equal(sum.dist.find((d) => d.stars === 2).count, 1);
  assert.equal(E.summarizeFeedback([]).overall, null);
});

test("feedback text for copying lists ratings and the comment", () => {
  const t = E.feedbackText({ overall: 4, parts: { coach: 5 }, comment: "Thanks!" });
  assert.match(t, /Overall: ★★★★☆ \(4\/5\)/);
  assert.match(t, /Child Coach: ★★★★★/);
  assert.match(t, /Thanks!$/);
});

test("feedback spreadsheet has one row per response, names from claude.ai, and no formulas", () => {
  const csv = E.feedbackCsv([
    { id: "u1", overall: 4, parts: { today: 5, coach: 3 }, comment: 'Loved it, "really"\nThanks', at: "2026-10-12T09:00:00Z" },
    { id: "u2", overall: 2, parts: {}, comment: "=HYPERLINK(\"http://x\")", at: "2026-10-13T09:00:00Z" },
    { id: "u3", overall: 0 },
  ], { u1: { name: "Asha", email: "asha@example.com" } });
  assert.ok(csv.startsWith("\ufeff"));
  const lines = csv.slice(1).trim().split("\r\n");
  assert.equal(lines[0], "Sent on,Name,Email,Overall (1-5),Today's activity,Explore library,Child Coach,School Companion,Habits & Yoga,Learning Plans,Growth Journey,Parent Resources,Comment");
  assert.equal(lines.length, 1 + 2); // header + 2 rated responses (unrated u3 is skipped), newest first
  assert.ok(lines[1].startsWith("2026-10-13,Name not shared,,2,"));
  assert.ok(lines[1].endsWith(`"'=HYPERLINK(""http://x"")"`)); // formula neutralised
  assert.equal(lines[2], '2026-10-12,Asha,asha@example.com,4,5,,3,,,,,,"Loved it, ""really""\nThanks"'); // line break kept inside the cell
  // Without any emails from claude.ai there's no empty Email column.
  const noEmail = E.feedbackCsv([{ id: "u1", overall: 5, parts: {}, comment: "", at: "2026-10-12" }], { u1: { name: "Asha", email: "" } }).slice(1).split("\r\n");
  assert.ok(noEmail[0].startsWith("Sent on,Name,Overall (1-5),"));
  assert.equal(noEmail[1], "2026-10-12,Asha,5,,,,,,,,,");
});

test("every activity has a written play guide that matches its steps and content rules", () => {
  const BANNED = /\b(spank|slap|smack|starve|smart|clever|naughty|bad (boy|girl))\b/i;
  for (const a of [...LS.ACTIVITIES, LS.FALLBACK_ACTIVITY]) {
    const g = LS.GUIDES[a.id];
    assert.ok(g, `guide missing for ${a.id}`);
    assert.equal(g.steps.length, a.steps.length, `${a.id}: one guide step per activity step`);
    for (const k of ["setup", "invite", "stuck", "wrap"]) assert.ok(g[k] && g[k].length <= 240, `${a.id}.${k}`);
    for (const s of g.steps) for (const k of ["do", "say", "tip"]) assert.ok(s[k] && s[k].length <= 260, `${a.id} step ${k}`);
    const text = [g.setup, g.invite, g.stuck, g.wrap, ...g.steps.flatMap((s) => [s.do, s.say, s.tip])].join(" ");
    assert.ok(!BANNED.test(text), `${a.id}: wording`);
    assert.ok(!/[\u2014<>]/.test(text), `${a.id}: no em dashes or markup`);
    assert.ok(!/\{(?!name\})/.test(text), `${a.id}: only {name} placeholders`);
  }
  assert.equal(Object.keys(LS.GUIDES).length, LS.ACTIVITIES.length + 1, "no guides for unknown activities");
});

test("play guide fills in the child's name and falls back when no guide is written", () => {
  const a = LS.ACTIVITIES[0];
  const g = E.playGuide(a, "Chiku");
  assert.ok(g.written && g.invite.includes("Chiku") && !JSON.stringify(g).includes("{name}"));
  const noName = E.playGuide(a, "");
  assert.ok(!JSON.stringify(noName).includes("{name}") && /^[A-Z]/.test(noName.invite));
  const plain = E.playGuide({ ...a, id: "no-guide" }, "Chiku");
  assert.equal(plain.written, false);
  assert.equal(plain.steps.length, a.steps.length);
  assert.equal(plain.steps[0].do, a.steps[0]);
});

test("practice sheets adapt to age and interests", () => {
  assert.equal(E.practiceLevelFor(36), 1); assert.equal(E.practiceLevelFor(54), 2); assert.equal(E.practiceLevelFor(72), 3);
  const boxes = (spec) => spec.items.filter((i) => i.t === "rect" && i.w === 120).length;
  const young = E.practiceSpec("count", "s", "Chiku", { months: 36 }), older = E.practiceSpec("count", "s", "Chiku", { months: 72 });
  assert.equal(young.level, 1); assert.equal(boxes(young), 4); assert.equal(boxes(older), 5);
  // A younger child's counting rows never go above 5; the parent's choice overrides age.
  for (const seed of ["a", "b", "c", "d"]) {
    const s = E.practiceSpec("count", seed, "", { months: 36, interests: [] });
    const rows = {}; for (const i of s.items) if (i.t === "circle" && i.r === 30) rows[i.y] = (rows[i.y] || 0) + 1;
    assert.ok(Object.values(rows).every((n) => n <= 5));
  }
  assert.equal(E.practiceSpec("count", "s", "", { months: 36, level: 3 }).level, 3);
  assert.equal(E.practiceSpec("pattern", "s", "", { interests: ["animals"] }).theme, "animals");
  assert.equal(E.practiceSpec("pattern", "s", "", { interests: [] }).theme, null);
  // Name tracing from the "Growing" level, not for starters.
  const traced = (spec) => spec.items.some((i) => i.t === "text" && i.dash);
  assert.ok(traced(E.practiceSpec("trace", "s", "Chiku", { months: 54 })));
  assert.ok(!traced(E.practiceSpec("trace", "s", "Chiku", { months: 36 })));
  assert.ok(E.practiceSheet("trace", "s", "<b>", { months: 60 }).includes("&lt;b&gt;"));
});

test("colouring pages follow the level: one big picture, four named pictures, or a colour key", () => {
  const pics = (spec) => spec.items.filter((i) => i.t !== "text").length;
  const starter = E.practiceSpec("colour", "s", "Chiku", { level: 1, interests: ["animals"] });
  assert.ok(starter.items.some((i) => i.width === 7), "thick lines for starters");
  const growing = E.practiceSpec("colour", "s", "Chiku", { level: 2, interests: ["vehicles"] });
  for (const w of ["car", "boat", "rocket"]) assert.ok(growing.items.some((i) => i.t === "text" && i.text === w), "named " + w);
  const ready = E.practiceSpec("colour", "s", "Chiku", { level: 3, interests: [] });
  assert.equal(ready.items.filter((i) => i.t === "text" && /^= (red|yellow|blue|green|orange|pink)$/.test(i.text)).length, 3, "three-colour key");
  assert.ok(pics(ready) > pics(growing) && pics(growing) > pics(starter));
  assert.ok(E.practiceSheet("colour", "s", "", { level: 1 }).includes("Colour the "));
});
