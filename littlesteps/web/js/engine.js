// Pure logic: dates, age, daily recommendations, learning plans, progress, content validation,
// assignment templates and practice sheets. No DOM access, so it runs in Node tests too.
(function () {
  const LS = (globalThis.LS = globalThis.LS || {});

  // ---------- Utilities ----------
  const pad = (n) => String(n).padStart(2, "0");
  const todayKey = (d = new Date()) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  const parseKey = (k) => { const [y, m, d] = String(k).split("-").map(Number); return new Date(y, (m || 1) - 1, d || 1); };
  const addDays = (k, n) => { const d = parseKey(k); d.setDate(d.getDate() + n); return todayKey(d); };
  const daysBetween = (a, b) => Math.round((parseKey(b) - parseKey(a)) / 86400000);
  const hash = (s) => { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return (h >>> 0) / 4294967295; };
  const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  // "5 Jan", or "5 Jan 2027" when the year differs from today's.
  const formatDate = (k, now = new Date()) => {
    if (!k) return "";
    const d = parseKey(k);
    const opts = { day: "numeric", month: "short" };
    if (d.getFullYear() !== now.getFullYear()) opts.year = "numeric";
    return d.toLocaleDateString("en-IN", opts);
  };
  const escapeHtml = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // Minimal, safe Markdown: escapes everything first, then allows ###/#### headings, bullets,
  // numbered lists and **bold**. No links, images or raw HTML.
  function mdLite(src) {
    const lines = escapeHtml(src).split(/\r?\n/);
    const out = [];
    let list = null;
    const close = () => { if (list) { out.push(`</${list}>`); list = null; } };
    const inline = (t) => t.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    for (const raw of lines) {
      const line = raw.trim();
      let m;
      if (!line) { close(); continue; }
      if ((m = line.match(/^#{1,4}\s+(.*)$/))) { close(); out.push(`<h4>${inline(m[1])}</h4>`); continue; }
      if ((m = line.match(/^[-*•]\s+(.*)$/))) { if (list !== "ul") { close(); out.push("<ul>"); list = "ul"; } out.push(`<li>${inline(m[1])}</li>`); continue; }
      if ((m = line.match(/^\d+[.)]\s+(.*)$/))) { if (list !== "ol") { close(); out.push("<ol>"); list = "ol"; } out.push(`<li>${inline(m[1])}</li>`); continue; }
      close();
      out.push(`<p>${inline(line)}</p>`);
    }
    close();
    return out.join("");
  }

  // ---------- Age ----------
  function monthsBetween(fromKey, toKey) {
    const a = parseKey(fromKey), b = parseKey(toKey);
    let m = (b.getFullYear() - a.getFullYear()) * 12 + (b.getMonth() - a.getMonth());
    if (b.getDate() < a.getDate()) m -= 1;
    return m;
  }
  function ageInMonths(child, onKey = todayKey()) {
    if (!child) return null;
    if (child.dob) return Math.max(0, monthsBetween(child.dob, onKey));
    if (Number.isFinite(child.ageMonths)) return child.ageMonths + Math.max(0, monthsBetween(child.ageRecorded || onKey, onKey));
    return null;
  }
  function ageShort(months) {
    if (months == null) return "";
    const y = Math.floor(months / 12), m = months % 12;
    return y < 2 ? `${months}m` : m ? `${y}y ${m}m` : `${y}y`;
  }
  function ageLabel(months) {
    if (months == null) return "";
    const y = Math.floor(months / 12), m = months % 12;
    const pl = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
    if (y < 2) return pl(months, "month");
    return m ? `${pl(y, "year")} ${pl(m, "month")}` : pl(y, "year");
  }

  // ---------- Recommendations ----------
  const byId = (acts) => Object.fromEntries(acts.map((x) => [x.id, x]));

  function goalTags(profile) {
    const ids = (profile && profile.goals) || [];
    const tags = new Set();
    for (const g of LS.PLAN_GOALS || []) if (ids.includes(g.id)) g.tags.forEach((t) => tags.add(t));
    return tags;
  }

  // Preferred difficulty from age, nudged by recent "too easy / too hard" feedback.
  function preferredDifficulty(months, journal) {
    let base = months == null ? 2 : months < 42 ? 1 : months < 66 ? 2 : 2.5;
    const recent = ((journal && journal.completions) || []).slice(-6);
    for (const c of recent) { if (c.fit === "easy") base += 0.3; if (c.fit === "hard") base -= 0.3; }
    return clamp(base, 1, 3);
  }

  function eligible(acts, months, { maxDuration, category, strictDuration } = {}) {
    return acts.filter((x) => {
      if (!x.published) return false;
      if (months != null && (months < x.ageMin - 3 || months > x.ageMax + 3)) return false;
      if (category && x.category !== category) return false;
      if (maxDuration) { const limit = strictDuration ? maxDuration : maxDuration + 5; if (x.duration > limit) return false; }
      return true;
    });
  }

  function scoreActivity(x, ctx) {
    let s = 0;
    if (ctx.themeCategory && x.category === ctx.themeCategory) s += 4;
    const interestHits = x.interests.filter((i) => ctx.interests.has(i)).length;
    s += Math.min(interestHits, 2) * 2;
    if (x.tags.some((t) => ctx.goalTags.has(t))) s += 2;
    const last = ctx.lastDone[x.id];
    if (last != null) { const ago = daysBetween(last, ctx.dateKey); if (ago < 14) s -= 6; else if (ago < 30) s -= 2; }
    const shown = ctx.lastShown[x.id];
    if (shown != null && shown !== ctx.dateKey && daysBetween(shown, ctx.dateKey) < 7) s -= 3;
    s -= Math.abs(x.difficulty - ctx.prefDifficulty);
    s += Math.min(ctx.lovedCategories[x.category] || 0, 2) * 0.5;
    s += hash(`${ctx.dateKey}|${x.id}|${ctx.salt}`) * 0.9; // deterministic variety per day
    return s;
  }

  function recommend(acts, profile, journal, dateKey = todayKey(), opts = {}) {
    const child = (profile && profile.child) || {};
    const months = ageInMonths(child, dateKey);
    const theme = themeForDate(dateKey);
    const maxDuration = opts.maxDuration || child.duration || 10;
    let pool = eligible(acts, months, { maxDuration, category: opts.category, strictDuration: !!opts.maxDuration });
    const exclude = new Set(opts.exclude || []);
    pool = pool.filter((x) => !exclude.has(x.id));
    if (!pool.length) return { activity: LS.FALLBACK_ACTIVITY, fallback: true, theme, months };

    const completions = (journal && journal.completions) || [];
    const lastDone = {}, lovedCategories = {};
    const actMap = byId(acts);
    for (const c of completions) {
      if (!lastDone[c.activityId] || c.date > lastDone[c.activityId]) lastDone[c.activityId] = c.date;
      if (c.engagement === "loved" && actMap[c.activityId]) { const cat = actMap[c.activityId].category; lovedCategories[cat] = (lovedCategories[cat] || 0) + 1; }
    }
    const lastShown = {};
    for (const [d, id] of Object.entries((journal && journal.daily) || {})) if (!lastShown[id] || d > lastShown[id]) lastShown[id] = d;

    const ctx = {
      dateKey, salt: opts.salt || "",
      themeCategory: opts.category ? null : theme.category,
      interests: new Set(child.interests || []),
      goalTags: goalTags(profile),
      lastDone, lastShown, lovedCategories,
      prefDifficulty: preferredDifficulty(months, journal),
    };
    const ranked = pool.map((x) => ({ x, s: scoreActivity(x, ctx) })).sort((p, q) => q.s - p.s);
    return { activity: ranked[0].x, alternatives: ranked.slice(1, 4).map((r) => r.x), fallback: false, theme, months };
  }

  function themeForDate(dateKey) {
    const themes = LS.DAILY_THEMES || [];
    return themes[parseKey(dateKey).getDay()] || { category: null, label: "Today" };
  }

  // Suggest which version to start with, based on where the child sits in the activity's age range.
  function adaptForAge(activity, months) {
    if (months == null || !activity) return { level: "standard", note: "" };
    if (months < activity.ageMin + 6) return { level: "easier", note: "Your child is at the younger end for this one. Start with the easier version." };
    if (months > activity.ageMax - 6) return { level: "harder", note: "Your child may find this easy. Try the more challenging version." };
    return { level: "standard", note: "" };
  }

  function searchActivities(acts, { q = "", category = "", months = null, maxDuration = 0 } = {}) {
    const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    return acts.filter((x) => {
      if (!x.published) return false;
      if (category && x.category !== category) return false;
      if (months != null && (months < x.ageMin - 3 || months > x.ageMax + 3)) return false;
      if (maxDuration && x.duration > maxDuration) return false;
      if (!terms.length) return true;
      const hay = [x.title, x.objective, x.why, x.tags.join(" "), x.interests.join(" "), x.culture.join(" ")].join(" ").toLowerCase();
      return terms.every((t) => hay.includes(t));
    });
  }

  // ---------- Learning plans ----------
  function planCandidates(acts, goal, profile, startKey) {
    const months = ageInMonths(profile && profile.child, startKey);
    const pool = eligible(acts, months, { maxDuration: Math.max((profile && profile.child && profile.child.duration) || 10, 15) });
    const tagSet = new Set(goal.tags);
    const ranked = pool
      .map((x) => ({ x, s: x.tags.filter((t) => tagSet.has(t)).length * 2 + (goal.categories.includes(x.category) ? 1 : 0) }))
      .filter((r) => r.s > 0)
      .sort((p, q) => q.s - p.s || p.x.difficulty - q.x.difficulty || p.x.id.localeCompare(q.x.id));
    // Prefer activities that match the goal's skills; use category-only matches only when few exist.
    const strong = ranked.filter((r) => r.s >= 2);
    return (strong.length >= 4 ? strong : ranked).map((r) => r.x);
  }

  function buildPlan(acts, goalId, profile, length = 7, startKey = todayKey()) {
    const goal = (LS.PLAN_GOALS || []).find((g) => g.id === goalId);
    if (!goal) throw new Error("Unknown goal: " + goalId);
    const cands = planCandidates(acts, goal, profile, startKey);
    const pool = cands.length ? cands : [LS.FALLBACK_ACTIVITY];
    // Take the best matches, then order gently from easier to harder.
    const chosen = pool.slice(0, Math.min(pool.length, length)).sort((p, q) => p.difficulty - q.difficulty);
    const days = [];
    for (let i = 0; i < length; i++) {
      const act = chosen[i % chosen.length];
      const alt = pool.find((x) => x.id !== act.id && !chosen.includes(x)) || pool.find((x) => x.id !== act.id) || null;
      days.push({ day: i + 1, date: addDays(startKey, i), activityId: act.id, altId: alt ? alt.id : null, revisit: i >= chosen.length, status: "pending", fit: null, note: "", review: (i + 1) % 7 === 0 });
    }
    return { id: uid(), goalId, goalName: goal.name, length, start: startKey, paused: false, days, reviews: {}, createdAt: new Date().toISOString() };
  }

  function currentPlanDay(plan, dateKey = todayKey()) {
    if (!plan) return null;
    const pending = plan.days.filter((d) => d.status === "pending");
    if (!pending.length) return null;
    const due = pending.filter((d) => d.date <= dateKey);
    return due.length ? due[0] : pending[0];
  }

  // After feedback on a day, re-pick the next pending day's activity so difficulty follows the child.
  function adjustPlan(plan, acts, profile, dayNumber, fit) {
    const p = JSON.parse(JSON.stringify(plan));
    const day = p.days.find((d) => d.day === dayNumber);
    if (!day) return p;
    day.fit = fit;
    const map = byId(acts);
    const cur = map[day.activityId] || LS.FALLBACK_ACTIVITY;
    const target = clamp(cur.difficulty + (fit === "easy" ? 1 : fit === "hard" ? -1 : 0), 1, 3);
    const next = p.days.find((d) => d.status === "pending" && d.day > dayNumber);
    if (!next || fit === "right") return p;
    const goal = (LS.PLAN_GOALS || []).find((g) => g.id === p.goalId);
    if (!goal) return p;
    // Use the easier or challenge version next time, and swap in a better-levelled activity if one exists.
    next.version = fit === "easy" ? "harder" : "easier";
    const used = new Set(p.days.filter((d) => d.day !== next.day).map((d) => d.activityId));
    const cands = planCandidates(acts, goal, profile, next.date).filter((x) => !used.has(x.id));
    const curNext = map[next.activityId] || LS.FALLBACK_ACTIVITY;
    const best = cands.sort((a, b) => Math.abs(a.difficulty - target) - Math.abs(b.difficulty - target))[0];
    if (best && Math.abs(best.difficulty - target) < Math.abs(curNext.difficulty - target)) { next.activityId = best.id; next.adjusted = fit === "easy" ? "stepped up" : "made gentler"; }
    return p;
  }

  // Resuming a paused plan moves remaining days to start from today, keeping finished history.
  function resumePlan(plan, dateKey = todayKey()) {
    const p = JSON.parse(JSON.stringify(plan));
    p.paused = false;
    let i = 0;
    for (const d of p.days) if (d.status === "pending") d.date = addDays(dateKey, i++);
    return p;
  }

  // ---------- Habits ----------
  function weekKeys(dateKey = todayKey()) {
    const d = parseKey(dateKey);
    const mondayOffset = (d.getDay() + 6) % 7;
    const start = addDays(dateKey, -mondayOffset);
    return Array.from({ length: 7 }, (_, i) => addDays(start, i));
  }

  function trimLogs(logs, keepDays = 180, dateKey = todayKey()) {
    const cutoff = addDays(dateKey, -keepDays);
    return Object.fromEntries(Object.entries(logs || {}).filter(([k]) => k >= cutoff));
  }

  // ---------- Progress ----------
  function summarizeProgress(acts, journal, habits, plan, dateKey = todayKey()) {
    const map = byId(acts.concat([LS.FALLBACK_ACTIVITY]));
    const comps = (journal && journal.completions) || [];
    const byCategory = Object.fromEntries((LS.CATEGORIES || []).map((c) => [c.id, 0]));
    const tagCount = {};
    for (const c of comps) {
      const a = map[c.activityId];
      if (!a) continue;
      byCategory[a.category] = (byCategory[a.category] || 0) + 1;
      if (c.engagement === "loved") for (const t of a.tags) tagCount[t] = (tagCount[t] || 0) + 1;
    }
    const week = weekKeys(dateKey);
    const thisWeek = comps.filter((c) => week.includes(c.date)).length;
    const logs = (habits && habits.logs) || {};
    const habitDaysThisWeek = week.filter((k) => (logs[k] || []).length > 0).length;
    const habitCounts = {};
    for (const k of week) for (const h of logs[k] || []) habitCounts[h] = (habitCounts[h] || 0) + 1;
    const explored = Object.values(byCategory).filter((n) => n > 0).length;
    const leastExplored = (LS.CATEGORIES || []).slice().sort((a, b) => (byCategory[a.id] || 0) - (byCategory[b.id] || 0))[0];
    const favorites = Object.entries(tagCount).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([t]) => t);
    const reflections = comps.filter((c) => c.reflection).slice(-5).reverse().map((c) => ({ date: c.date, text: c.reflection, title: (map[c.activityId] || {}).title }));
    const nextSteps = [];
    if (leastExplored) nextSteps.push({ kind: "category", category: leastExplored.id, text: `Try something from ${leastExplored.name}. It's the area you've explored least so far.` });
    if (!plan) nextSteps.push({ kind: "plan", text: "Pick a gentle 7-day plan around one goal that matters to your family." });
    if (habitDaysThisWeek < 3) nextSteps.push({ kind: "habits", text: "Choose one habit to practise together this week. Small and steady beats perfect." });
    return { total: comps.length, unique: new Set(comps.map((c) => c.activityId)).size, thisWeek, byCategory, explored, favorites, reflections, habitDaysThisWeek, habitCounts, nextSteps };
  }

  // ---------- Content validation (editorial checks) ----------
  const REQUIRED = ["id", "title", "category", "objective", "why", "materials", "steps", "say", "learn", "easier", "harder", "adapt", "reflection"];
  const RISK_WORDS = /\b(water|knife|balloon|coin|grain|rice|dal|chana|glass|scissor|stone|bead|clay|dough|torch|climb|road|traffic|cooking|stove|fruit|glitter)/i;
  const BANNED = /\b(spank|slap|smack|hit (him|her|them)|hold (your|their) breath|starve|lock (him|her|them)|shame)/i;
  const normTitle = (t) => t.toLowerCase().replace(/[^a-z0-9]+/g, " ").replace(/\b(the|a|an|and)\b/g, "").replace(/\s+/g, " ").trim();

  function validateActivity(x, categoryIds) {
    const issues = [];
    for (const f of REQUIRED) {
      const v = x[f];
      if (v == null || (Array.isArray(v) ? v.length === 0 : String(v).trim() === "")) issues.push(`missing ${f}`);
    }
    if (categoryIds && !categoryIds.has(x.category)) issues.push(`unknown category ${x.category}`);
    if (!(x.ageMin >= 24 && x.ageMax <= 96 && x.ageMin < x.ageMax)) issues.push("age range must sit within 24 to 96 months");
    if (!(x.duration >= 1 && x.duration <= 30)) issues.push("duration must be 1 to 30 minutes");
    if (![1, 2, 3].includes(x.difficulty)) issues.push("difficulty must be 1, 2 or 3");
    if ((x.steps || []).length < 3) issues.push("needs at least 3 steps");
    const instructional = [...(x.steps || []), ...(x.say || [])].join(" ");
    if (BANNED.test(instructional)) issues.push("instructions contain unsafe or punitive wording");
    const all = [x.title, ...(x.materials || []), ...(x.steps || [])].join(" ");
    if (RISK_WORDS.test(all) && !String(x.safety || "").trim()) issues.push("involves a possible hazard but has no safety note");
    return issues;
  }

  function validateContent(acts) {
    const categoryIds = new Set((LS.CATEGORIES || []).map((c) => c.id));
    const report = [];
    const ids = new Map(), titles = new Map();
    for (const x of acts) {
      const issues = validateActivity(x, categoryIds);
      if (ids.has(x.id)) issues.push(`duplicate id (also ${ids.get(x.id)})`);
      ids.set(x.id, x.title);
      const nt = normTitle(x.title || "");
      if (titles.has(nt)) issues.push(`duplicate title (also ${titles.get(nt)})`);
      titles.set(nt, x.id);
      if (issues.length) report.push({ id: x.id, title: x.title, issues });
    }
    return report;
  }

  // ---------- School companion ----------
  const ASSIGNMENT_TYPES = [
    { id: "drawing", label: "Drawing or colouring" },
    { id: "craft", label: "Craft" },
    { id: "show-and-tell", label: "Show-and-tell" },
    { id: "story", label: "Story or rhyme recitation" },
    { id: "festival", label: "Festival or theme day" },
    { id: "worksheet", label: "Worksheet" },
    { id: "project", label: "Project or model" },
    { id: "other", label: "Something else" },
  ];

  function assignmentTemplate(type, title = "") {
    const t = title || "this activity";
    const base = {
      drawing: { materials: ["Paper or the school sheet", "Crayons or colour pencils", "Pencil and eraser"],
        parentPrep: ["Read the instructions with your child", "Set up a clear table with materials"],
        childCan: ["Choose colours", "Draw and colour the main picture", "Tell you about the drawing"],
        parentHelp: ["Talk about ideas before starting", "Help write the name or label if asked"],
        explain: `Your teacher wants to see your picture of ${t}. You get to decide how it looks!` },
      craft: { materials: ["Paper or card", "Glue", "Safe scissors (adult handles sharp ones)", "Decorations from home"],
        parentPrep: ["Collect materials ahead of time", "Cut tricky shapes in advance if needed"],
        childCan: ["Choose decorations", "Stick, fold and decorate", "Explain what they made"],
        parentHelp: ["Cutting with sharp tools", "Holding parts while glue dries"],
        explain: `We're going to make ${t} together, and you'll be the main maker.` },
      "show-and-tell": { materials: ["The object to show", "A bag to carry it safely"],
        parentPrep: ["Help pick an object", "Practise once or twice at home"],
        childCan: ["Choose the object", "Say 2 to 3 things about it", "Answer a question"],
        parentHelp: ["Help remember the three points", "Be the practice audience"],
        explain: `You'll show your class something special and tell them about it. We'll practise at home first.` },
      story: { materials: ["The story or rhyme text", "Props or pictures (optional)"],
        parentPrep: ["Read the story aloud a few times", "Break it into small parts"],
        childCan: ["Learn the lines a bit at a time", "Add actions", "Perform for family"],
        parentHelp: ["Read with expression", "Give gentle prompts, not corrections"],
        explain: `You're going to tell ${t} to your class. Actions will help you remember it.` },
      festival: { materials: ["Costume or colour-theme clothes, if requested", "Simple props from home"],
        parentPrep: ["Check the theme, colour or dress code", "Talk about the festival or theme"],
        childCan: ["Pick parts of the outfit or prop", "Learn one fact to share"],
        parentHelp: ["Arrange clothing", "Help with tricky fastenings"],
        explain: `There's a special day at school for ${t}. Let's find out about it together.` },
      worksheet: { materials: ["The worksheet", "Pencil, eraser, crayons"],
        parentPrep: ["Read the instructions together", "Choose a calm time"],
        childCan: ["Attempt every question", "Ask for help when stuck"],
        parentHelp: ["Explain instructions, not answers", "Use real objects to explain counting or shapes"],
        explain: `This sheet is practice for your brain. It's okay to make mistakes and try again.` },
      project: { materials: ["Cardboard, paper, glue, tape", "Recyclables from home"],
        parentPrep: ["Break the project into small sessions", "Collect materials"],
        childCan: ["Share ideas for the design", "Build and decorate the parts they can", "Explain the project"],
        parentHelp: ["Cutting, hot glue or heavy parts", "Keeping sessions short"],
        explain: `We're going to build ${t} step by step over a few days.` },
      other: { materials: ["Check the school's note for materials"],
        parentPrep: ["Read the note carefully", "Ask the teacher if anything is unclear"],
        childCan: ["Do as much as they can on their own"],
        parentHelp: ["Help only where safety or skill needs it"],
        explain: `Your teacher has asked us to do ${t}. Let's do it together.` },
    }[type] || null;
    const b = base || assignmentTemplate("other", title);
    if (!base) return b;
    return {
      materials: b.materials.slice(),
      parentPrep: b.parentPrep.slice(),
      childCan: b.childCan.slice(),
      parentHelp: b.parentHelp.slice(),
      childExplanation: b.explain,
      checklist: [...b.parentPrep, ...b.materials.map((m) => "Get ready: " + m), "Child works on it", "Pack it for school"].map((text) => ({ text, done: false })),
    };
  }

  // Sanitize AI-extracted assignment JSON into the known shape, with length caps.
  function sanitizeAssignment(obj) {
    const s = (v, n = 300) => String(v == null ? "" : v).replace(/[\u0000-\u001f]/g, " ").trim().slice(0, n);
    const arr = (v, n = 8) => (Array.isArray(v) ? v : []).map((x) => s(x, 200)).filter(Boolean).slice(0, n);
    const o = obj && typeof obj === "object" ? obj : {};
    const type = ASSIGNMENT_TYPES.some((t) => t.id === o.type) ? o.type : "other";
    const due = /^\d{4}-\d{2}-\d{2}$/.test(String(o.dueDate || "")) ? o.dueDate : "";
    return {
      title: s(o.title, 120) || "School activity",
      subject: s(o.subject, 60),
      type, dueDate: due,
      schoolExpects: s(o.schoolExpects, 600),
      materials: arr(o.materials, 12),
      parentPrep: arr(o.parentPrep),
      childCan: arr(o.childCan),
      parentHelp: arr(o.parentHelp),
      childExplanation: s(o.childExplanation, 400),
      steps: arr(o.steps, 10),
      ideas: arr(o.ideas, 6),
    };
  }

  // ---------- Practice sheets (SVG, printable) ----------
  function practiceSheet(kind, seed = "x", childName = "") {
    const W = 794, H = 1123; // A4 at 96dpi
    const r = (i) => hash(seed + "|" + i);
    const parts = [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="Arial, sans-serif">`, `<rect width="${W}" height="${H}" fill="#ffffff"/>`];
    const title = { count: "Count and write", trace: "Trace the lines", pattern: "What comes next?" }[kind] || "Practice";
    parts.push(`<text x="60" y="80" font-size="34" fill="#222">${escapeHtml(title)}</text>`);
    parts.push(`<text x="60" y="120" font-size="18" fill="#555">Name: ${escapeHtml(childName) || "________________"}</text>`);
    if (kind === "count") {
      for (let row = 0; row < 5; row++) {
        const n = 1 + Math.floor(r(row) * (row < 2 ? 5 : 9));
        const y = 200 + row * 180;
        for (let i = 0; i < n; i++) parts.push(`<circle cx="${90 + (i % 5) * 70}" cy="${y + Math.floor(i / 5) * 70}" r="24" fill="none" stroke="#333" stroke-width="3"/>`);
        parts.push(`<rect x="560" y="${y - 40}" width="120" height="110" rx="12" fill="none" stroke="#333" stroke-width="3"/>`);
      }
    } else if (kind === "trace") {
      const shapes = [
        (y) => `M60 ${y} ` + Array.from({ length: 12 }, (_, i) => `L${110 + i * 55} ${y + (i % 2 ? -50 : 0)}`).join(" "),
        (y) => `M60 ${y} ` + Array.from({ length: 6 }, (_, i) => `Q${100 + i * 110} ${y - 80} ${150 + i * 110} ${y}`).join(" "),
        (y) => `M60 ${y} ` + Array.from({ length: 6 }, (_, i) => `L${115 + i * 110} ${y} L${115 + i * 110} ${y - 60} L${170 + i * 110} ${y - 60} L${170 + i * 110} ${y}`).join(" "),
        (y) => `M60 ${y - 30} L734 ${y - 30}`,
      ];
      shapes.forEach((f, i) => parts.push(`<path d="${f(260 + i * 220)}" fill="none" stroke="#777" stroke-width="5" stroke-dasharray="10 12" stroke-linecap="round"/>`));
    } else {
      const shape = (k, x, y) => k === 0 ? `<circle cx="${x}" cy="${y}" r="28" fill="none" stroke="#333" stroke-width="3"/>` : k === 1 ? `<rect x="${x - 28}" y="${y - 28}" width="56" height="56" fill="none" stroke="#333" stroke-width="3"/>` : `<path d="M${x} ${y - 32} L${x + 32} ${y + 28} L${x - 32} ${y + 28} Z" fill="none" stroke="#333" stroke-width="3"/>`;
      const patterns = [[0, 1], [0, 0, 1], [0, 1, 2], [1, 2], [2, 2, 0]];
      patterns.forEach((p, row) => {
        const y = 220 + row * 180;
        for (let i = 0; i < 7; i++) parts.push(shape(p[i % p.length], 90 + i * 90, y));
        parts.push(`<rect x="${90 + 7 * 90 - 40}" y="${y - 40}" width="80" height="80" rx="10" fill="none" stroke="#333" stroke-width="3" stroke-dasharray="8 6"/>`);
      });
    }
    parts.push(`<text x="60" y="${H - 40}" font-size="14" fill="#888">Optional practice. Stop while it's still fun.</text></svg>`);
    return parts.join("");
  }

  LS.util = { todayKey, parseKey, formatDate, addDays, daysBetween, hash, uid, clamp, escapeHtml, mdLite, weekKeys, trimLogs };
  LS.engine = { ageInMonths, ageLabel, ageShort, monthsBetween, recommend, themeForDate, adaptForAge, searchActivities, eligible, preferredDifficulty,
    buildPlan, currentPlanDay, adjustPlan, resumePlan, summarizeProgress, validateActivity, validateContent,
    ASSIGNMENT_TYPES, assignmentTemplate, sanitizeAssignment, practiceSheet };
})();
