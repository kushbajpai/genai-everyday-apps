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
  // FNV-1a with a final mixing step, so inputs that differ only slightly still give unrelated values.
  const hash = (s) => {
    let h = 2166136261;
    for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
    h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b); h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16;
    return (h >>> 0) / 4294967295;
  };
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

  // ---------- Play guide ----------
  // The step-by-step script shown when a parent taps Start. Uses the written guide when there is
  // one (content/guides.js) and otherwise builds a plainer one from the activity itself.
  function playGuide(a, name = "") {
    if (!a) return null;
    const nick = String(name || "").trim().slice(0, 40);
    const fill = (t) => {
      let s = String(t || "");
      s = nick ? s.replace(/\{name\}/g, nick) : s.replace(/\{name\},?\s*/g, "");
      return s.charAt(0).toUpperCase() + s.slice(1);
    };
    const g = (LS.GUIDES || {})[a.id];
    const steps = a.steps.map((st, i) => {
      const gs = g && g.steps && g.steps[i];
      return { do: fill(gs ? gs.do : st), say: fill(gs ? gs.say : a.say[i] || ""), tip: fill(gs ? gs.tip : "") };
    });
    return {
      written: !!g,
      setup: fill(g ? g.setup : `Get ready: ${a.materials.join(", ")}.`),
      invite: fill(g ? g.invite : `{name}, do you want to play ${a.title} with me?`),
      steps,
      stuck: fill(g ? g.stuck : `Try the easier version: ${a.easier}`),
      wrap: fill(g ? g.wrap : a.say[a.say.length - 1] || "Thank you for playing with me."),
    };
  }

  // ---------- Practice sheets ----------
  // A sheet is described once as a list of simple drawing items, then drawn as SVG for the
  // on-screen preview and onto a canvas for the PNG picture parents save and print.
  // Sheets adapt to the child: the level follows age (or the parent's choice) and the pictures
  // follow interests (animals, vehicles, food...). Same seed + options always draws the same sheet.
  const PRACTICE_LEVELS = [
    { id: 1, name: "Starter", hint: "Big pictures, small numbers, simple lines" },
    { id: 2, name: "Growing", hint: "Counting to 7, more line shapes, name tracing" },
    { id: 3, name: "Ready for more", hint: "Counting to 10, trickier patterns" },
  ];
  const practiceLevelFor = (months) => (months == null ? 2 : months < 48 ? 1 : months < 66 ? 2 : 3);

  // Simple outline pictures, each drawn around (x, y) at size s.
  const PIC_SETS = {
    animals: ["fish", "ladybug", "butterfly"], vehicles: ["car", "boat", "rocket"], nature: ["flower", "leaf", "sun"],
    cooking: ["apple", "carrot", "cup"], music: ["note", "drum", "bell"], sports: ["ball", "cone", "flag"],
    stories: ["house", "crown", "heart"], pretend: ["crown", "house", "heart"], art: ["heart", "flower", "star"],
    science: ["rocket", "sun", "star"], building: ["house", "square", "triangle"], numbers: ["circle", "square", "triangle"],
  };
  const SHAPES = ["circle", "square", "triangle", "diamond", "star", "dot"];
  const PIC_NAME = { note: "music note" };

  function practiceSpec(kind, seed = "x", childName = "", opts = {}) {
    const W = 794, H = 1123; // A4 at 96dpi
    const level = [1, 2, 3].includes(opts.level) ? opts.level : practiceLevelFor(opts.months ?? null);
    let n = 0;
    const rnd = () => hash(`${seed}|${kind}|${level}|${n++}`);
    const pick = (arr) => arr[Math.floor(rnd() * arr.length)];
    const shuffle = (arr) => arr.map((v) => [rnd(), v]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
    const INK = "#333333", WHITE = "#ffffff";
    let lw = 3; // line width for pictures; colouring pages use thicker lines
    const items = [];
    const text = (x, y, size, fill, str, extra) => items.push({ t: "text", x, y, size, fill, text: str, ...extra });
    const P = (d, fill) => items.push({ t: "path", d, stroke: INK, width: lw, ...(fill ? { fill } : {}) });
    const C = (x, y, r, fill) => items.push({ t: "circle", x, y, r, stroke: INK, width: lw, ...(fill ? { fill } : {}) });
    const f = (v) => Number(v.toFixed(1));
    const pic = (k, x, y, s) => {
      const X = (m) => f(x + s * m), Y = (m) => f(y + s * m);
      switch (k) {
        case "circle": return C(x, y, s);
        case "dot": return C(x, y, f(s * 0.8), INK);
        case "square": return items.push({ t: "rect", x: X(-1), y: Y(-1), w: f(s * 2), h: f(s * 2), stroke: INK, width: lw });
        case "triangle": return P(`M${x} ${Y(-1.15)} L${X(1.15)} ${Y(1)} L${X(-1.15)} ${Y(1)} Z`);
        case "diamond": return P(`M${x} ${Y(-1.2)} L${X(1)} ${y} L${x} ${Y(1.2)} L${X(-1)} ${y} Z`);
        case "star": {
          const pts = Array.from({ length: 10 }, (_, i) => { const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? s * 0.45 : s * 1.1; return `${f(x + rr * Math.cos(a))} ${f(y + rr * Math.sin(a))}`; });
          return P(`M${pts.join(" L")} Z`);
        }
        case "fish": P(`M${X(-1)} ${y} Q${x} ${Y(-0.85)} ${X(0.6)} ${y} Q${x} ${Y(0.85)} ${X(-1)} ${y} Z`); P(`M${X(0.6)} ${y} L${X(1.1)} ${Y(-0.5)} L${X(1.1)} ${Y(0.5)} Z`); return C(X(-0.5), Y(-0.1), f(s * 0.1), INK);
        case "ladybug": C(x, Y(0.15), f(s * 0.85)); C(x, Y(-0.75), f(s * 0.35), INK); P(`M${x} ${Y(-0.7)} L${x} ${Y(1)}`); C(X(-0.4), Y(-0.05), f(s * 0.14), INK); C(X(0.4), Y(-0.05), f(s * 0.14), INK); C(X(-0.35), Y(0.5), f(s * 0.12), INK); return C(X(0.35), Y(0.5), f(s * 0.12), INK);
        case "butterfly": C(X(-0.5), Y(-0.35), f(s * 0.5)); C(X(0.5), Y(-0.35), f(s * 0.5)); C(X(-0.42), Y(0.5), f(s * 0.38)); C(X(0.42), Y(0.5), f(s * 0.38)); return P(`M${x} ${Y(-0.9)} L${x} ${Y(0.9)}`);
        case "car": P(`M${X(-1.1)} ${Y(0.35)} L${X(-1.1)} ${Y(-0.15)} L${X(-0.55)} ${Y(-0.2)} L${X(-0.3)} ${Y(-0.7)} L${X(0.45)} ${Y(-0.7)} L${X(0.7)} ${Y(-0.2)} L${X(1.1)} ${Y(-0.1)} L${X(1.1)} ${Y(0.35)} Z`); C(X(-0.6), Y(0.4), f(s * 0.28), WHITE); return C(X(0.6), Y(0.4), f(s * 0.28), WHITE);
        case "boat": P(`M${X(-1.1)} ${Y(0.2)} L${X(1.1)} ${Y(0.2)} L${X(0.7)} ${Y(0.8)} L${X(-0.7)} ${Y(0.8)} Z`); P(`M${x} ${Y(0.2)} L${x} ${Y(-1.1)}`); return P(`M${x} ${Y(-1)} L${X(0.75)} ${Y(0.05)} L${x} ${Y(0.05)} Z`);
        case "rocket": P(`M${x} ${Y(-1.2)} Q${X(0.6)} ${Y(-0.5)} ${X(0.45)} ${Y(0.6)} L${X(-0.45)} ${Y(0.6)} Q${X(-0.6)} ${Y(-0.5)} ${x} ${Y(-1.2)} Z`); P(`M${X(-0.45)} ${Y(0.6)} L${X(-0.8)} ${Y(1)} L${X(-0.5)} ${Y(0.15)}`); P(`M${X(0.45)} ${Y(0.6)} L${X(0.8)} ${Y(1)} L${X(0.5)} ${Y(0.15)}`); return C(x, Y(-0.35), f(s * 0.22));
        case "flower": for (let i = 0; i < 5; i++) { const a = -Math.PI / 2 + (i * 2 * Math.PI) / 5; C(f(x + s * 0.6 * Math.cos(a)), f(y + s * 0.6 * Math.sin(a)), f(s * 0.42)); } return C(x, y, f(s * 0.32), WHITE);
        case "leaf": P(`M${X(-0.9)} ${Y(0.9)} Q${X(-0.9)} ${Y(-0.9)} ${X(0.9)} ${Y(-0.9)} Q${X(0.9)} ${Y(0.9)} ${X(-0.9)} ${Y(0.9)} Z`); return P(`M${X(-0.9)} ${Y(0.9)} L${X(0.45)} ${Y(-0.45)}`);
        case "sun": C(x, y, f(s * 0.5)); return P(Array.from({ length: 8 }, (_, i) => { const a = (i * Math.PI) / 4; return `M${f(x + s * 0.72 * Math.cos(a))} ${f(y + s * 0.72 * Math.sin(a))} L${f(x + s * 1.1 * Math.cos(a))} ${f(y + s * 1.1 * Math.sin(a))}`; }).join(" "));
        case "apple": P(`M${x} ${Y(-0.55)} C${X(0.9)} ${Y(-1)} ${X(1.2)} ${Y(0.6)} ${x} ${Y(0.95)} C${X(-1.2)} ${Y(0.6)} ${X(-0.9)} ${Y(-1)} ${x} ${Y(-0.55)} Z`); P(`M${x} ${Y(-0.55)} L${X(0.15)} ${Y(-1.05)}`); return P(`M${X(0.1)} ${Y(-0.85)} Q${X(0.55)} ${Y(-1.15)} ${X(0.65)} ${Y(-0.8)} Q${X(0.3)} ${Y(-0.6)} ${X(0.1)} ${Y(-0.85)} Z`);
        case "carrot": P(`M${X(-0.4)} ${Y(-0.6)} L${X(0.4)} ${Y(-0.6)} L${x} ${Y(1.15)} Z`); return P(`M${x} ${Y(-0.6)} L${x} ${Y(-1.15)} M${x} ${Y(-0.6)} L${X(-0.35)} ${Y(-1.05)} M${x} ${Y(-0.6)} L${X(0.35)} ${Y(-1.05)}`);
        case "cup": P(`M${X(-0.65)} ${Y(-0.7)} L${X(0.6)} ${Y(-0.7)} L${X(0.5)} ${Y(0.8)} L${X(-0.55)} ${Y(0.8)} Z`); return P(`M${X(0.58)} ${Y(-0.4)} Q${X(1.2)} ${Y(-0.1)} ${X(0.53)} ${Y(0.35)}`);
        case "note": C(X(-0.25), Y(0.7), f(s * 0.32), INK); P(`M${X(0.07)} ${Y(0.7)} L${X(0.07)} ${Y(-1)}`); return P(`M${X(0.07)} ${Y(-1)} Q${X(0.75)} ${Y(-0.6)} ${X(0.55)} ${Y(-0.05)}`);
        case "drum": P(`M${X(-1)} ${Y(-0.45)} A${f(s)} ${f(s * 0.3)} 0 1 0 ${X(1)} ${Y(-0.45)} A${f(s)} ${f(s * 0.3)} 0 1 0 ${X(-1)} ${Y(-0.45)} Z`); return P(`M${X(-1)} ${Y(-0.45)} L${X(-1)} ${Y(0.6)} A${f(s)} ${f(s * 0.3)} 0 0 0 ${X(1)} ${Y(0.6)} L${X(1)} ${Y(-0.45)}`);
        case "bell": P(`M${X(-0.85)} ${Y(0.6)} Q${X(-0.75)} ${Y(-0.95)} ${x} ${Y(-0.95)} Q${X(0.75)} ${Y(-0.95)} ${X(0.85)} ${Y(0.6)} Z`); return C(x, Y(0.82), f(s * 0.18), INK);
        case "ball": C(x, y, s); return P(`M${X(-1)} ${y} Q${x} ${Y(0.5)} ${X(1)} ${y} M${x} ${Y(-1)} Q${X(-0.5)} ${y} ${x} ${Y(1)}`);
        case "cone": P(`M${x} ${Y(-1.1)} L${X(0.6)} ${Y(0.8)} L${X(-0.6)} ${Y(0.8)} Z`); P(`M${X(-0.95)} ${Y(0.8)} L${X(0.95)} ${Y(0.8)}`); return P(`M${X(-0.3)} ${Y(-0.15)} L${X(0.3)} ${Y(-0.15)}`);
        case "flag": P(`M${X(-0.6)} ${Y(1.1)} L${X(-0.6)} ${Y(-1.1)}`); return P(`M${X(-0.6)} ${Y(-1.1)} L${X(0.9)} ${Y(-0.6)} L${X(-0.6)} ${Y(-0.1)} Z`);
        case "house": items.push({ t: "rect", x: X(-0.8), y: Y(-0.1), w: f(s * 1.6), h: f(s * 1.1), stroke: INK, width: lw }); P(`M${X(-1.05)} ${Y(-0.1)} L${x} ${Y(-1.1)} L${X(1.05)} ${Y(-0.1)} Z`); return items.push({ t: "rect", x: X(-0.22), y: Y(0.4), w: f(s * 0.44), h: f(s * 0.6), stroke: INK, width: lw });
        case "crown": return P(`M${X(-1)} ${Y(0.6)} L${X(-1)} ${Y(-0.5)} L${X(-0.5)} ${y} L${x} ${Y(-0.8)} L${X(0.5)} ${y} L${X(1)} ${Y(-0.5)} L${X(1)} ${Y(0.6)} Z`);
        case "heart": return P(`M${x} ${Y(0.95)} C${X(-1.4)} ${Y(-0.1)} ${X(-0.7)} ${Y(-1.2)} ${x} ${Y(-0.45)} C${X(0.7)} ${Y(-1.2)} ${X(1.4)} ${Y(-0.1)} ${x} ${Y(0.95)} Z`);
        default: return C(x, y, s);
      }
    };

    // Picture pool from interests, rotated by seed so each new sheet can show a different theme.
    const themes = (opts.interests || []).filter((i) => PIC_SETS[i]);
    const theme = themes.length ? pick(themes) : null;
    const pool = theme ? [...new Set([...PIC_SETS[theme], ...themes.flatMap((t) => PIC_SETS[t])])] : SHAPES.slice();
    // Top up a short theme with friendly pictures rather than plain shapes.
    for (const extra of shuffle(["star", "heart", "sun", "ball", "flower", "house"])) if (pool.length < 5 && !pool.includes(extra)) pool.push(extra);

    const title = { count: "Count and write", trace: "Trace the lines", pattern: "What comes next?", colour: "Colour it in" }[kind] || "Practice";
    text(60, 80, 34, "#222222", title);
    text(60, 120, 18, "#555555", "Name: " + (String(childName || "").slice(0, 40) || "________________"));

    if (kind === "count") {
      const rows = level === 1 ? 4 : 5, max = [5, 7, 10][level - 1], min = level === 3 ? 3 : 1;
      const size = level === 1 ? 30 : 24, gap = level === 1 ? 95 : 80, rowH = level === 1 ? 220 : 180;
      text(60, 160, 16, "#777777", "Count the pictures in each row. Write the number in the box.");
      let used = [];
      for (let row = 0; row < rows; row++) {
        let count; do { count = min + Math.floor(rnd() * (max - min + 1)); } while (used.includes(count) && used.length < max - min + 1 && rows <= max - min + 1);
        used.push(count);
        const k = pool[row % pool.length], y = 240 + row * rowH;
        for (let i = 0; i < count; i++) pic(k, 90 + (i % 5) * gap, y + Math.floor(i / 5) * 75, size);
        items.push({ t: "rect", x: 580, y: y - 40, w: 120, h: 110, rx: 12, stroke: INK, width: lw });
      }
    } else if (kind === "trace") {
      text(60, 160, 16, "#777777", "Start at the green dot. Go slowly along the dashes.");
      const GENERATORS = {
        straight: (y) => `M60 ${y} L734 ${y}`,
        standing: (y, a) => Array.from({ length: 6 }, (_, i) => `M${95 + i * 112} ${y - a} L${95 + i * 112} ${y}`).join(" "),
        slopes: (y, a) => Array.from({ length: 6 }, (_, i) => `M${70 + i * 112} ${y - a} L${120 + i * 112} ${y}`).join(" "),
        hills: (y, a) => `M60 ${y} ` + Array.from({ length: 6 }, (_, i) => `Q${115 + i * 110} ${y - a * 1.6} ${170 + i * 110} ${y}`).join(" "),
        zigzag: (y, a) => `M60 ${y} ` + Array.from({ length: 12 }, (_, i) => `L${110 + i * 55} ${y - (i % 2 ? 0 : a)}`).join(" "),
        castle: (y, a) => `M60 ${y} ` + Array.from({ length: 6 }, (_, i) => `L${115 + i * 110} ${y} L${115 + i * 110} ${y - a} L${170 + i * 110} ${y - a} L${170 + i * 110} ${y}`).join(" "),
        waves: (y, a) => `M60 ${y} ` + Array.from({ length: 12 }, (_, i) => `Q${88 + i * 56} ${y + (i % 2 ? a : -a) * 0.9} ${116 + i * 56} ${y}`).join(" "),
        mountains: (y, a) => `M60 ${y} ` + Array.from({ length: 7 }, (_, i) => `L${108 + i * 96} ${y - a} L${156 + i * 96} ${y}`).join(" "),
        circles: (y, a) => Array.from({ length: 6 }, (_, i) => { const cx = 110 + i * 112, rr = a / 2; return `M${cx - rr} ${y - rr} A${rr} ${rr} 0 1 0 ${cx + rr} ${y - rr} A${rr} ${rr} 0 1 0 ${cx - rr} ${y - rr}`; }).join(" "),
      };
      const byLevel = [["straight", "standing", "slopes", "hills"], ["straight", "standing", "slopes", "hills", "zigzag", "waves", "circles"], ["zigzag", "castle", "waves", "mountains", "circles", "hills"]][level - 1];
      const name = String(childName || "").trim().slice(0, 12);
      const withName = level >= 2 && name;
      const chosen = shuffle(byLevel).slice(0, withName ? 3 : 4);
      const width = level === 1 ? 7 : 5;
      chosen.forEach((g, i) => {
        const y = 300 + i * 210, a = (level === 1 ? 55 : 40) + Math.round(rnd() * 30), d = GENERATORS[g](y, a);
        items.push({ t: "path", d, stroke: "#777777", width, dash: [10, 12] });
        // A green dot where every stroke starts.
        for (const m of d.matchAll(/M(\d+(?:\.\d+)?) (\d+(?:\.\d+)?)/g)) items.push({ t: "circle", x: Number(m[1]), y: Number(m[2]), r: 7, stroke: "#2b8a5a", width: 2, fill: "#2b8a5a" });
      });
      if (withName) {
        const size = Math.round(Math.min(130, 660 / (name.length * 0.62)));
        text(60, 300 + 3 * 210 - 120, 16, "#777777", "Trace your name.");
        text(60, 300 + 3 * 210 + 20, size, "none", name, { stroke: "#777777", width: 3, dash: [8, 8], bold: true });
      }
    } else if (kind === "colour") {
      // Colouring keeps to friendly pictures even when no interests are set.
      const pics = theme ? pool : shuffle(["sun", "flower", "house", "heart", "star", "ball", "fish", "apple"]);
      if (level === 1) {
        const k = pick(pics.slice(0, 3));
        text(60, 160, 16, "#777777", `Colour the ${PIC_NAME[k] || k}. Any colours you like!`);
        lw = 7; pic(k, W / 2, 620, 230);
      } else if (level === 2) {
        text(60, 160, 16, "#777777", "Colour each picture. Say its name as you colour.");
        lw = 5;
        pics.slice(0, 4).forEach((k, i) => {
          const cx = 220 + (i % 2) * 354, cy = 370 + Math.floor(i / 2) * 400;
          pic(k, cx, cy, 105);
          text(cx - (PIC_NAME[k] || k).length * 9, cy + 175, 32, "#555555", PIC_NAME[k] || k);
        });
      } else {
        const kinds = pics.slice(0, 3), colours = shuffle(["red", "yellow", "blue", "green", "orange", "pink"]).slice(0, 3);
        text(60, 160, 16, "#777777", "Read the colour key. Colour every picture the right colour.");
        lw = 3;
        kinds.forEach((k, i) => { const y = 225 + i * 62; pic(k, 95, y, 22); text(140, y + 9, 26, "#333333", `= ${colours[i]}`); });
        lw = 4;
        const grid = shuffle([...kinds, ...kinds, ...kinds, ...kinds]);
        grid.forEach((k, i) => pic(k, 130 + (i % 4) * 180, 520 + Math.floor(i / 4) * 170, 52));
      }
    } else {
      text(60, 160, 16, "#777777", "Look at each row. Draw the picture that comes next in the box.");
      const PATTERNS = [["AB", "AAB", "ABB", "AB"], ["AB", "AAB", "ABB", "ABC", "AABB"], ["ABC", "AABB", "ABAC", "ABCC", "AABC", "ABBC"]][level - 1];
      const rows = level === 1 ? 4 : 5, perRow = level === 1 ? 6 : 7, size = level === 1 ? 30 : 26, gap = level === 1 ? 95 : 85, rowH = level === 1 ? 220 : 180;
      shuffle(PATTERNS).concat(shuffle(PATTERNS)).slice(0, rows).forEach((pat, row) => {
        const set = shuffle(pool).slice(0, 3), y = 250 + row * rowH;
        for (let i = 0; i < perRow; i++) pic(set["ABC".indexOf(pat[i % pat.length])], 90 + i * gap, y, size);
        items.push({ t: "rect", x: 90 + perRow * gap - 42, y: y - 44, w: 88, h: 88, rx: 10, stroke: INK, width: lw, dash: [8, 6] });
      });
    }
    const made = [String(childName || "").trim().slice(0, 30) && `Made for ${String(childName).trim().slice(0, 30)}`, `Level: ${PRACTICE_LEVELS[level - 1].name}`, theme && `Pictures: ${theme}`].filter(Boolean).join("  ·  ");
    text(60, H - 64, 14, "#888888", made);
    text(60, H - 40, 14, "#888888", "Optional practice. Stop while it's still fun.");
    return { w: W, h: H, items, level, theme };
  }

  function practiceSvg(spec) {
    const out = [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${spec.w} ${spec.h}" width="${spec.w}" height="${spec.h}" font-family="Arial, sans-serif">`, `<rect width="${spec.w}" height="${spec.h}" fill="#ffffff"/>`];
    const st = (it) => `fill="${it.fill || "none"}" stroke="${it.stroke}" stroke-width="${it.width}"${it.dash ? ` stroke-dasharray="${it.dash.join(" ")}" stroke-linecap="round"` : ""}`;
    for (const it of spec.items) {
      if (it.t === "text") out.push(`<text x="${it.x}" y="${it.y}" font-size="${it.size}" fill="${it.fill}"${it.bold ? ' font-weight="bold"' : ""}${it.stroke ? ` stroke="${it.stroke}" stroke-width="${it.width}"` : ""}${it.dash ? ` stroke-dasharray="${it.dash.join(" ")}"` : ""}>${escapeHtml(it.text)}</text>`);
      else if (it.t === "circle") out.push(`<circle cx="${it.x}" cy="${it.y}" r="${it.r}" ${st(it)}/>`);
      else if (it.t === "rect") out.push(`<rect x="${it.x}" y="${it.y}" width="${it.w}" height="${it.h}"${it.rx ? ` rx="${it.rx}"` : ""} ${st(it)}/>`);
      else if (it.t === "path") out.push(`<path d="${it.d}" ${st(it)}/>`);
    }
    out.push("</svg>");
    return out.join("");
  }

  // Draws a sheet onto a 2D canvas context (used to make the PNG). Path2D understands SVG path data.
  function drawPractice(ctx, spec, scaleX = 1, scaleY = scaleX) {
    ctx.save();
    ctx.scale(scaleX, scaleY);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, spec.w, spec.h);
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    for (const it of spec.items) {
      if (it.t === "text") {
        ctx.font = `${it.bold ? "bold " : ""}${it.size}px Arial, sans-serif`;
        if (it.fill !== "none") { ctx.fillStyle = it.fill; ctx.fillText(it.text, it.x, it.y); }
        if (it.stroke) { ctx.setLineDash(it.dash || []); ctx.lineWidth = it.width; ctx.strokeStyle = it.stroke; ctx.strokeText(it.text, it.x, it.y); }
        continue;
      }
      ctx.setLineDash(it.dash || []);
      ctx.lineWidth = it.width; ctx.strokeStyle = it.stroke;
      let p;
      if (it.t === "circle") { p = new Path2D(); p.arc(it.x, it.y, it.r, 0, Math.PI * 2); }
      else if (it.t === "rect") { p = new Path2D(); if (it.rx && p.roundRect) p.roundRect(it.x, it.y, it.w, it.h, it.rx); else p.rect(it.x, it.y, it.w, it.h); }
      else p = new Path2D(it.d);
      if (it.fill) { ctx.fillStyle = it.fill; ctx.fill(p); }
      ctx.stroke(p);
    }
    ctx.restore();
  }

  const practiceSheet = (kind, seed, childName, opts) => practiceSvg(practiceSpec(kind, seed, childName, opts));

  // A4 at 300 dpi, the size printers and photo apps expect for a full page.
  const A4_PRINT = { width: 2480, height: 3508, dpi: 300 };

  // Adds a pHYs chunk to PNG bytes so the image declares its print resolution (and so prints at A4).
  function pngWithDpi(bytes, dpi) {
    const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const sig = [137, 80, 78, 71, 13, 10, 26, 10];
    if (src.length < 33 || sig.some((b, i) => src[i] !== b)) throw new Error("not a PNG");
    const ppm = Math.round(dpi / 0.0254);
    const chunk = new Uint8Array(21);
    const dv = new DataView(chunk.buffer);
    dv.setUint32(0, 9);
    chunk.set([112, 72, 89, 115], 4); // "pHYs"
    dv.setUint32(8, ppm); dv.setUint32(12, ppm); chunk[16] = 1; // pixels per metre, unit = metre
    dv.setUint32(17, crc32(chunk.subarray(4, 17)));
    const ihdrEnd = 8 + 25; // signature + IHDR (length, type, 13 data bytes, crc)
    const out = new Uint8Array(src.length + chunk.length);
    out.set(src.subarray(0, ihdrEnd), 0);
    out.set(chunk, ihdrEnd);
    out.set(src.subarray(ihdrEnd), ihdrEnd + chunk.length);
    return out;
  }
  let CRC_TABLE = null;
  function crc32(buf) {
    if (!CRC_TABLE) CRC_TABLE = Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
    let c = 0xffffffff;
    for (const b of buf) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  }

  // ---------- Feedback ----------
  const FEEDBACK_PARTS = [
    { id: "today", name: "Today's activity" },
    { id: "explore", name: "Explore library" },
    { id: "coach", name: "Child Coach" },
    { id: "school", name: "School Companion" },
    { id: "habits", name: "Habits & Yoga" },
    { id: "plans", name: "Learning Plans" },
    { id: "growth", name: "Growth Journey" },
    { id: "resources", name: "Parent Resources" },
  ];

  // Cleans a feedback entry to the known shape: ratings 1 to 5, parts from the list, short comment.
  function sanitizeFeedback(f) {
    const o = f && typeof f === "object" ? f : {};
    const star = (v) => (Number.isInteger(v) && v >= 1 && v <= 5 ? v : null);
    const parts = {};
    for (const p of FEEDBACK_PARTS) { const v = star(o.parts && o.parts[p.id]); if (v) parts[p.id] = v; }
    return { overall: star(o.overall), parts, comment: String(o.comment || "").replace(/[\u0000-\u0008\u000b-\u001f]/g, " ").trim().slice(0, 1000), at: typeof o.at === "string" ? o.at.slice(0, 40) : "" };
  }

  // Summary for the app owner: averages, how many rated each part, and every response newest first.
  // `from` is the sender's account id (the feedback document's id), resolved to a name only when shown.
  function summarizeFeedback(entries) {
    const list = (entries || []).map((e) => ({ ...sanitizeFeedback(e), from: e && typeof e.id === "string" ? e.id : null })).filter((f) => f.overall);
    const avg = (xs) => (xs.length ? Math.round((xs.reduce((a, b) => a + b, 0) / xs.length) * 10) / 10 : null);
    const parts = FEEDBACK_PARTS.map((p) => { const xs = list.map((f) => f.parts[p.id]).filter(Boolean); return { ...p, avg: avg(xs), count: xs.length }; });
    const dist = [5, 4, 3, 2, 1].map((n) => ({ stars: n, count: list.filter((f) => f.overall === n).length }));
    const responses = list.slice().sort((a, b) => b.at.localeCompare(a.at));
    const comments = responses.filter((f) => f.comment).map((f) => ({ overall: f.overall, comment: f.comment, at: f.at, from: f.from }));
    return { count: list.length, overall: avg(list.map((f) => f.overall)), dist, parts, comments, responses };
  }

  // Spreadsheet (CSV) of every response for the owner. `people` maps sender id -> {name, email}.
  // Starts with a byte-order mark so Excel reads Hindi and other scripts correctly, and guards
  // cells that start with = + - @ so a comment can never run as a spreadsheet formula.
  function feedbackCsv(entries, people = {}) {
    const cell = (v) => {
      let s = v == null ? "" : String(v);
      if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
      return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const responses = summarizeFeedback(entries).responses;
    const who = (f) => (f.from && people[f.from]) || {};
    const withEmail = responses.some((f) => who(f).email); // only when claude.ai shares emails
    const head = ["Sent on", "Name", ...(withEmail ? ["Email"] : []), "Overall (1-5)", ...FEEDBACK_PARTS.map((p) => p.name), "Comment"];
    const rows = responses.map((f) => [f.at ? f.at.slice(0, 10) : "", who(f).name || "Name not shared", ...(withEmail ? [who(f).email || ""] : []), f.overall, ...FEEDBACK_PARTS.map((p) => f.parts[p.id] || ""), f.comment]);
    return "\ufeff" + [head, ...rows].map((r) => r.map(cell).join(",")).join("\r\n") + "\r\n";
  }

  // Plain-text version a parent can paste into a message.
  function feedbackText(f) {
    const x = sanitizeFeedback(f), stars = (n) => "★".repeat(n) + "☆".repeat(5 - n);
    const lines = [`${LS.config ? LS.config.productName : "LittleSteps"} feedback`, `Overall: ${x.overall ? stars(x.overall) + ` (${x.overall}/5)` : "not rated"}`];
    for (const p of FEEDBACK_PARTS) if (x.parts[p.id]) lines.push(`${p.name}: ${stars(x.parts[p.id])}`);
    if (x.comment) lines.push("", x.comment);
    return lines.join("\n");
  }

  LS.util = { todayKey, parseKey, formatDate, addDays, daysBetween, hash, uid, clamp, escapeHtml, mdLite, weekKeys, trimLogs };
  LS.engine = { ageInMonths, ageLabel, ageShort, monthsBetween, recommend, themeForDate, adaptForAge, playGuide, searchActivities, eligible, preferredDifficulty,
    buildPlan, currentPlanDay, adjustPlan, resumePlan, summarizeProgress, validateActivity, validateContent,
    ASSIGNMENT_TYPES, assignmentTemplate, sanitizeAssignment, practiceSpec, practiceSvg, PRACTICE_LEVELS, practiceLevelFor, drawPractice, practiceSheet, A4_PRINT, pngWithDpi, FEEDBACK_PARTS, sanitizeFeedback, summarizeFeedback, feedbackText, feedbackCsv };
})();
