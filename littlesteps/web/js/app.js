// App controller: state, rendering, event handling and the Claude-powered features.
(function () {
  const LS = (globalThis.LS = globalThis.LS || {});
  const U = LS.util, E = LS.engine, V = LS.views;
  const store = LS.store;
  const D = () => store.data;
  const ROUTES = ["today", "explore", "coach", "school", "habits", "plans", "growth", "resources", "profile", "feedback"];

  const S = {
    route: "today",
    ready: false,
    rec: null,
    ui: {
      sheet: null, toast: null, completing: null, versionTab: null, obStep: 0, draft: {},
      explore: { q: "", cat: "", ageFit: true, dur: "" },
      coachBusy: false, schoolNew: false, schoolOpen: null, schoolBusy: false, schoolError: "", schoolDraft: null, practice: null, exportText: "",
      picks: {},
      fb: { loaded: false, draft: { parts: {}, overall: 0, comment: "" }, mine: null, savedTo: null, editing: false, error: "", busy: false, owner: false, all: null, allError: "" },
    },
    ai: { sample: null, images: null, downloads: null, reason: "" },
    abort: null,
  };

  const actById = (id) => LS.ACTIVITIES.find((a) => a.id === id) || (id === LS.FALLBACK_ACTIVITY.id ? LS.FALLBACK_ACTIVITY : null);
  const months = () => (D().profile ? E.ageInMonths(D().profile.child) : null);
  const translateLang = () => { const l = D().profile && D().profile.child.language; return S.ai.sample && l && l !== "English" ? l : null; };

  // ---------- Today's recommendation ----------
  function todayRec(force) {
    const tk = U.todayKey(), j = D().journal;
    if (!force && S.rec && S.rec.date === tk) return S.rec;
    const pinned = j.daily[tk] && actById(j.daily[tk]);
    const r = E.recommend(LS.ACTIVITIES, D().profile, j, tk);
    if (pinned) { r.activity = pinned; r.fallback = false; r.alternatives = (r.alternatives || []).filter((x) => x.id !== pinned.id); }
    else if (!r.fallback) { j.daily[tk] = r.activity.id; store.save("journal"); }
    S.rec = Object.assign(r, { date: tk });
    return S.rec;
  }
  function setToday(activity, alternatives) {
    const tk = U.todayKey();
    D().journal.daily[tk] = activity.id; store.save("journal");
    S.rec = { activity, alternatives: alternatives || [], fallback: false, theme: E.themeForDate(tk), months: months(), date: tk };
    S.ui.versionTab = null; S.ui.completing = null;
  }

  // ---------- Rendering ----------
  const root = () => document.getElementById("app");
  function render() {
    const el = root();
    if (!el) return;
    const scrollY = window.scrollY;
    if (!S.ready) { el.innerHTML = V.loading(); return; }
    if (!D().profile) { el.innerHTML = V.onboarding(); return; }
    const view = V[S.route] || V.today;
    const openPanels = [...el.querySelectorAll("details[id][open]")].map((d) => d.id);
    el.innerHTML = V.layout(view());
    for (const id of openPanels) { const d = document.getElementById(id); if (d) d.open = true; }
    window.scrollTo(0, scrollY);
  }
  function go(route) {
    S.route = ROUTES.includes(route) ? route : "today";
    S.ui.sheet = null; S.ui.completing = null; S.ui.versionTab = null;
    if (route !== "school") S.ui.schoolOpen = null;
    if (S.route === "feedback") loadFeedback();
    try { history.replaceState(null, "", "#" + S.route); } catch (e) { /* sandboxed */ }
    render();
    window.scrollTo(0, 0);
  }
  let toastTimer;
  function toast(msg) { S.ui.toast = msg; render(); clearTimeout(toastTimer); toastTimer = setTimeout(() => { S.ui.toast = null; render(); }, 2600); }

  // ---------- Onboarding ----------
  function finishOnboarding() {
    const d = S.ui.draft, tk = U.todayKey();
    const child = {
      nickname: (d.nickname || "").trim().slice(0, 40) || "My child",
      interests: d.interests || [], duration: d.duration || 10,
      language: d.language || "English", schoolStage: d.schoolStage || "",
      challenges: (d.challenges || "").trim(), adaptations: (d.adaptations || "").trim(),
    };
    if ((d.ageMode || "dob") === "dob" && d.dob) child.dob = d.dob;
    else { child.ageMonths = U.clamp(Number(d.years || 0) * 12 + Number(d.months || 0), 12, 108); child.ageRecorded = tk; }
    D().profile = { parentName: (d.parentName || "").trim().slice(0, 40), child, goals: d.goals || [], settings: { reminders: { school: true, weekly: true, habits: false } }, createdAt: new Date().toISOString() };
    store.save("profile");
    S.ui.draft = {}; S.ui.obStep = 0; S.rec = null;
    go("today");
    toast(`Welcome! Here's today's idea for ${child.nickname}.`);
  }

  function loadSample() {
    const tk = U.todayKey();
    const dob = U.addDays(tk, -(4 * 365 + 60));
    D().profile = { parentName: "", sample: true, child: { nickname: "Meera", dob, interests: ["animals", "art", "stories"], duration: 10, language: "English", schoolStage: "LKG / Pre-K", challenges: "Bedtime takes a long time.", adaptations: "" }, goals: ["bedtime", "confidence"], settings: { reminders: { school: true, weekly: true, habits: false } }, createdAt: new Date().toISOString() };
    const pick = ["lang-picture-walk", "phy-animal-walks", "emo-feelings-mirror", "cre-art-tray", "mind-flower-candle", "rw-shape-hunt"];
    D().journal.completions = pick.map((id, i) => ({ id: U.uid(), activityId: id, date: U.addDays(tk, -(i + 1) * 2), engagement: i % 3 === 2 ? "ok" : "loved", fit: "right", reflection: i === 0 ? "She guessed the ending before we read it!" : i === 4 ? "Used candle breathing when her tower fell." : "" }));
    const logs = {};
    for (let i = 1; i <= 5; i++) logs[U.addDays(tk, -i)] = i % 2 ? ["brush", "handwash", "bedtime"] : ["brush", "water"];
    D().habits.logs = logs;
    const t = E.assignmentTemplate("show-and-tell", "My favourite toy");
    D().school.assignments = [{ id: U.uid(), title: "Show-and-tell: my favourite toy", subject: "Speaking", type: "show-and-tell", dueDate: U.addDays(tk, 2), note: "Children may bring one favourite toy and speak about it for one minute.", schoolExpects: "Bring one toy and say a few sentences about it.", ...t, steps: [], ideas: ["Pick a toy with a story", "Practise for teddies first"], done: false, source: "template", createdAt: new Date().toISOString() }];
    D().plans.active = E.buildPlan(LS.ACTIVITIES, "bedtime", D().profile, 7, U.addDays(tk, -2));
    D().plans.active.days[0].status = "done"; D().plans.active.days[0].fit = "right";
    D().plans.active.days[1].status = "done"; D().plans.active.days[1].fit = "easy";
    ["profile", "journal", "habits", "school", "plans"].forEach((k) => store.save(k));
    S.rec = null;
    go("today");
  }

  // ---------- Completion ----------
  function recordCompletion(activityId, ctx, form) {
    const picks = S.ui.picks;
    const entry = { id: U.uid(), activityId, date: U.todayKey(), at: new Date().toISOString(), engagement: picks.engagement || null, fit: picks.fit || null, reflection: (form.reflection.value || "").trim().slice(0, 600) };
    D().journal.completions.push(entry);
    store.save("journal");
    if (ctx.startsWith("plan:")) {
      const day = Number(ctx.slice(5));
      let plan = D().plans.active;
      const d = plan && plan.days.find((x) => x.day === day);
      if (d) {
        d.status = "done"; d.activityId = activityId;
        if (entry.fit) plan = E.adjustPlan(plan, LS.ACTIVITIES, D().profile, day, entry.fit);
        D().plans.active = plan; store.save("plans");
      }
    } else {
      // An activity done from Today or the sheet also completes a matching current plan day.
      const plan = D().plans.active, cur = plan && !plan.paused && E.currentPlanDay(plan);
      if (cur && cur.activityId === activityId) { cur.status = "done"; cur.fit = entry.fit; D().plans.active = entry.fit ? E.adjustPlan(plan, LS.ACTIVITIES, D().profile, cur.day, entry.fit) : plan; store.save("plans"); }
    }
    S.ui.completing = null; S.ui.picks = {};
    if (S.ui.sheet && S.ui.sheet.type === "activity") S.ui.sheet = null;
    toast(entry.engagement === "not-today" ? "Saved. Some days are like that, and that's okay." : "Saved. Lovely time together.");
  }

  // ---------- Coach ----------
  function currentConversation(create, title) {
    const c = D().coach;
    let conv = c.conversations.find((x) => x.id === c.currentId);
    if (!conv && create) { conv = { id: U.uid(), title: (title || "Conversation").slice(0, 60), messages: [], updatedAt: new Date().toISOString() }; c.conversations.push(conv); c.currentId = conv.id; }
    return conv;
  }

  function findConversation(id) {
    const c = D().coach;
    let conv = c.conversations.find((x) => x.id === id);
    if (!conv) { conv = { id, title: "Conversation", messages: [], updatedAt: new Date().toISOString() }; c.conversations.push(conv); }
    return conv;
  }

  async function coachSend(text) {
    text = String(text || "").trim().slice(0, 2000);
    if (!text || S.ui.coachBusy) return;
    const convId = currentConversation(true, text).id;
    // Always look the conversation up again: saving may trim it while an answer is streaming.
    const conv = () => findConversation(convId);
    const triage = LS.safety.triage(text);
    conv().messages.push({ role: "user", content: text, at: new Date().toISOString(), triage: triage || undefined });
    conv().updatedAt = new Date().toISOString();
    store.save("coach");

    if (!S.ai.sample) {
      const urgent = triage && triage.level !== "professional";
      const f = urgent ? { title: "Safety first", body: "Please follow the steps above first. When everyone is safe, come back and I'll help you think through what happened and what to do next." } : LS.safety.matchFallback(text);
      conv().messages.push({ role: "assistant", content: f.body, source: "library", reason: f.title });
      store.save("coach"); render(); scrollChat();
      return;
    }

    S.ui.coachBusy = true; render(); scrollChat();
    const p = D().profile, cc = D().coach;
    const rules = LS.safety.coachRules({
      productName: LS.config.productName,
      language: p.child.language || "English",
      childContext: LS.safety.childContext(p, E.ageLabel(months()), cc.memory, cc.shareProfile),
    });
    const history = conv().messages.slice(-LS.config.maxCoachTurns).map((m) => ({ role: m.role, content: m.content }));
    while (history.length && history[0].role !== "user") history.shift();
    S.abort = new AbortController();
    let partial = "";
    try {
      const { text: answer, truncated } = await S.ai.sample([{ role: "user", content: rules }, ...history], {
        cache: false, signal: S.abort.signal,
        onText: ({ text: t }) => { partial = t; S.ui.streamText = t; const b = document.getElementById("stream-bubble"); if (b) b.innerHTML = U.mdLite(t); },
      });
      conv().messages.push({ role: "assistant", content: answer, partial: truncated || undefined });
    } catch (e) {
      const code = e && e.code;
      if (code === "cancelled") { if (e.text || partial) conv().messages.push({ role: "assistant", content: e.text || partial, partial: true }); }
      else if (["not_granted", "sampling_disabled", "not_declared", "capability_disabled", "capability_removed"].includes(code)) {
        S.ai.sample = null; S.ai.reason = code === "not_granted" ? "Live AI answers are turned off for this app" : "Live AI answers aren't available here";
        const f = LS.safety.matchFallback(text);
        conv().messages.push({ role: "assistant", content: f.body, source: "library", reason: f.title });
      } else if (code === "refused") {
        conv().messages.push({ role: "assistant", content: "I can't help with that one. If you're worried about your child's safety or health, please contact your paediatrician, or call 112 in an emergency.", source: "library" });
      } else {
        const f = LS.safety.matchFallback(text);
        const why = code === "rate_limited" ? "Claude is busy or you've reached a usage limit. Try again in a little while." : code === "session_expired" ? "Please sign in to claude.ai again." : "The live answer didn't come through. Here's our curated guide meanwhile.";
        if (e && e.text) conv().messages.push({ role: "assistant", content: e.text, partial: true });
        conv().messages.push({ role: "assistant", content: `**${why}**\n\n${f.body}`, source: "library", reason: f.title });
      }
    } finally {
      S.ui.coachBusy = false; S.ui.streamText = ""; S.abort = null;
      conv().updatedAt = new Date().toISOString();
      store.save("coach"); render(); scrollChat();
    }
  }
  function scrollChat() { const c = document.getElementById("chat"); if (c && c.lastElementChild) c.lastElementChild.scrollIntoView({ block: "nearest" }); }

  // ---------- School ----------
  async function schoolCreate(form, mode) {
    const f = Object.fromEntries(new FormData(form).entries());
    const draft = { title: (f.title || "").trim(), type: f.type, dueDate: f.dueDate || "", subject: (f.subject || "").trim(), note: (f.note || "").trim() };
    S.ui.schoolDraft = draft; S.ui.schoolError = "";
    const photo = form.querySelector("#sa-photo") && form.querySelector("#sa-photo").files[0];
    let plan;
    if (mode === "ai" && S.ai.sample) {
      if (!draft.note && !photo && !draft.title) { S.ui.schoolError = "Add the school's note, a photo or at least a title so there's something to read."; render(); return; }
      S.ui.schoolBusy = true; render();
      try {
        const doc = [draft.title && `Title given by parent: ${draft.title}`, draft.dueDate && `Due date given by parent: ${draft.dueDate}`, draft.note].filter(Boolean).join("\n");
        const raw = await S.ai.sample.json(LS.safety.schoolExtractionPrompt(doc, U.todayKey(), E.ASSIGNMENT_TYPES.map((t) => t.id)), photo ? { images: [photo] } : {});
        const x = E.sanitizeAssignment(raw);
        const t = E.assignmentTemplate(x.type, x.title);
        plan = { ...x, title: draft.title || x.title, dueDate: draft.dueDate || x.dueDate, subject: draft.subject || x.subject, type: draft.type || x.type,
          materials: x.materials.length ? x.materials : t.materials, parentPrep: x.parentPrep.length ? x.parentPrep : t.parentPrep, childCan: x.childCan.length ? x.childCan : t.childCan,
          parentHelp: x.parentHelp.length ? x.parentHelp : t.parentHelp, childExplanation: x.childExplanation || t.childExplanation, source: "ai" };
        plan.checklist = [...plan.parentPrep, ...plan.materials.map((m) => "Get ready: " + m), ...(plan.steps.length ? plan.steps : ["Child works on it"]), "Pack it for school"].slice(0, 20).map((text) => ({ text, done: false }));
      } catch (e) {
        S.ui.schoolBusy = false;
        const code = e && e.code;
        if (["not_granted", "sampling_disabled", "not_declared", "capability_disabled", "capability_removed"].includes(code)) { S.ai.sample = null; S.ui.schoolError = "AI reading isn't available here. Use “Create a plan” instead."; }
        else if (code === "image_rejected" || code === "images_unavailable") S.ui.schoolError = "That photo couldn't be read. Try a clearer JPG or PNG, or type the instructions.";
        else if (code === "invalid_json") S.ui.schoolError = "The note couldn't be turned into a plan. Try again, or use “Create a plan”.";
        else if (code === "rate_limited") S.ui.schoolError = "Claude is busy or you've reached a usage limit. Try again later, or use “Create a plan”.";
        else if (code !== "cancelled") S.ui.schoolError = "Something went wrong reading the note. Try again, or use “Create a plan”.";
        render(); return;
      }
      S.ui.schoolBusy = false;
    } else {
      if (!draft.title) { S.ui.schoolError = "Give the activity a short name."; render(); return; }
      draft.type = draft.type || "other";
      const t = E.assignmentTemplate(draft.type, draft.title);
      plan = { ...draft, ...t, schoolExpects: draft.note ? draft.note.slice(0, 600) : "", steps: [], ideas: [], source: "template" };
    }
    const item = { id: U.uid(), note: draft.note, done: false, createdAt: new Date().toISOString(), ...plan };
    D().school.assignments.push(item); store.save("school");
    S.ui.schoolNew = false; S.ui.schoolDraft = null; S.ui.schoolOpen = item.id;
    render(); window.scrollTo(0, 0);
  }

  // ---------- Translation of "what you can say" ----------
  async function translateSay(id) {
    const a = actById(id), lang = translateLang(), out = document.getElementById("say-translated");
    if (!a || !lang || !out) return;
    out.innerHTML = `<p class="muted small"><span class="thinking"><i></i><i></i><i></i></span></p>`;
    try {
      const arr = await S.ai.sample.json(`Translate these short phrases that a parent says to a young child into natural, simple, warm ${lang}. Use the script normally used for ${lang} (for Hinglish use Roman script). Reply with only a JSON array of strings in the same order.\n\n${JSON.stringify(a.say)}`, { modelTier: "quick" });
      out.innerHTML = `<div class="say">${(Array.isArray(arr) ? arr : []).slice(0, 6).map((s) => `<q>${U.escapeHtml(String(s))}</q>`).join("")}</div>`;
    } catch (e) { out.innerHTML = `<p class="muted small">Translation isn't available right now.</p>`; }
  }

  // ---------- Download helper ----------
  // Offers a file through claude.ai's save dialog. Returns true when the parent saved it.
  async function offerFile(filename, data, fallback) {
    if (S.ai.downloads) {
      try { const r = await S.ai.downloads.save({ filename, data }); return r && r.status === "saved"; }
      catch (e) {
        if (e && e.code === "declined") return false;
        if (e && e.code === "rate_limited") { toast("A save is already open. Finish that one first."); return false; }
      }
    }
    fallback && fallback();
    return false;
  }

  // Draws the current practice sheet as an A4 PNG: 2480 x 3508 pixels, marked as 300 dpi.
  async function practicePng(pr) {
    const spec = E.practiceSpec(pr.kind, pr.seed, D().profile.child.nickname, practiceOpts(pr));
    const { width, height, dpi } = E.A4_PRINT, c = document.createElement("canvas");
    c.width = width; c.height = height;
    E.drawPractice(c.getContext("2d"), spec, width / spec.w, height / spec.h);
    const blob = await new Promise((resolve, reject) => c.toBlob((b) => (b ? resolve(b) : reject(new Error("no image"))), "image/png"));
    try { return new Blob([E.pngWithDpi(await blob.arrayBuffer(), dpi)], { type: "image/png" }); }
    catch (e) { return blob; } // still a full-resolution A4 picture, just without the print-size note
  }
  // Sheets follow the child's age and interests; the parent can pick a different level.
  const practiceOpts = (pr) => ({ months: LS.app.months(), interests: D().profile.child.interests || [], level: pr && pr.level });
  function newPractice(kind, level) {
    if (S.ui.practice && S.ui.practice.pngUrl) URL.revokeObjectURL(S.ui.practice.pngUrl);
    const prev = S.ui.practice && S.ui.practice.svg;
    let pr, spec, svg;
    // Retry a few seeds so "Make a new one" never shows the same sheet again.
    for (let i = 0; i < 8; i++) {
      pr = { kind, seed: U.uid(), level: level || null, pngUrl: null };
      spec = E.practiceSpec(kind, pr.seed, D().profile.child.nickname, practiceOpts(pr));
      svg = E.practiceSvg(spec);
      if (svg !== prev) break;
    }
    S.ui.practice = { ...pr, svg, shownLevel: spec.level, theme: spec.theme };
    render();
  }

  async function copyText(text, fromId) {
    try { await navigator.clipboard.writeText(text); toast("Copied"); }
    catch (e) { const t = document.getElementById(fromId || "export-text"); if (t) { t.focus(); t.select(); } toast("Select the text and copy it"); }
  }

  // ---------- Feedback ----------
  async function loadFeedback() {
    const fb = S.ui.fb;
    const [mine, owner] = await Promise.all([store.myFeedback(), store.isOwner()]);
    fb.mine = mine; fb.loaded = true; fb.owner = owner;
    if (mine && !fb.savedTo) fb.savedTo = store.mode === "cloud" && !localStorageHas("feedback") ? "account" : "browser";
    render();
    if (owner) loadAllFeedback();
  }
  function localStorageHas(key) { try { return !!localStorage.getItem("littlesteps:v1:" + key); } catch (e) { return false; } }
  async function loadAllFeedback() {
    const fb = S.ui.fb;
    try {
      const all = await store.allFeedback();
      fb.people = await store.people([...new Set(all.map((f) => f.id).filter(Boolean))]);
      fb.all = all; fb.allError = "";
    } catch (e) { fb.all = null; fb.allError = "Couldn't load feedback right now. Try Refresh in a moment."; }
    if (S.route === "feedback") render();
  }

  // ---------- Event handling ----------
  const H = {
    nav: (el) => go(el.dataset.route),
    "open-more": () => { S.ui.sheet = { type: "more" }; render(); },
    "close-sheet": () => { S.ui.sheet = null; S.ui.completing = null; render(); },
    backdrop: (el, ev) => { if (ev.target === el) H["close-sheet"](); },
    "sample-exit": async () => { await store.wipe(); S.rec = null; S.ui.obStep = 1; render(); },

    "ob-start": () => { S.ui.obStep = 1; render(); },
    "ob-sample": () => loadSample(),
    "ob-back": () => { S.ui.obStep = Math.max(0, S.ui.obStep - 1); render(); },
    "ob-agemode": (el) => { const form = el.closest("form"); if (form) Object.assign(S.ui.draft, Object.fromEntries(new FormData(form).entries())); S.ui.draft.ageMode = el.dataset.mode; render(); },
    "ob-duration": (el) => { S.ui.draft.duration = Number(el.dataset.value); render(); },
    "toggle-chip": (el) => {
      const g = el.dataset.group, v = el.dataset.value;
      const map = { interests: ["draft", "interests"], goals: ["draft", "goals"], "pf-interests": ["ui", "pfInterests"], "pf-goals": ["ui", "pfGoals"] }[g];
      if (!map) return;
      const holder = map[0] === "draft" ? S.ui.draft : S.ui;
      let cur = holder[map[1]];
      if (!cur) cur = g === "pf-interests" ? (D().profile.child.interests || []).slice() : g === "pf-goals" ? (D().profile.goals || []).slice() : [];
      holder[map[1]] = cur.includes(v) ? cur.filter((x) => x !== v) : [...cur, v];
      el.setAttribute("aria-pressed", String(holder[map[1]].includes(v)));
    },
    pick: (el) => {
      const g = el.dataset.group;
      S.ui.picks[g] = S.ui.picks[g] === el.dataset.value ? null : el.dataset.value;
      el.parentElement.querySelectorAll("[data-act=pick]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.value === S.ui.picks[g])));
    },

    "open-activity": (el) => { S.ui.sheet = { type: "activity", id: el.dataset.id }; S.ui.completing = null; S.ui.versionTab = null; render(); },
    "version-tab": (el) => { S.ui.versionTab = el.dataset.tab; render(); },
    "start-activity": (el) => { S.ui.sheet = { type: "focus", id: el.dataset.id, step: 0 }; render(); },
    "focus-step": (el) => {
      const sh = S.ui.sheet, a = actById(sh.id);
      sh.step = U.clamp(sh.step + Number(el.dataset.dir), 0, a.steps.length + 2); sh.help = null; render();
      document.querySelector(".sheet")?.scrollTo({ top: 0 });
    },
    "focus-help": (el) => { const sh = S.ui.sheet; sh.help = sh.help === el.dataset.help ? null : el.dataset.help; render(); },
    "focus-got": (el) => { const sh = S.ui.sheet, k = Number(el.dataset.k), got = sh.got || []; sh.got = got.includes(k) ? got.filter((x) => x !== k) : [...got, k]; render(); },
    "focus-finish": (el) => {
      const id = el.dataset.id; S.ui.sheet = null; S.ui.completing = id; S.ui.picks = {};
      const onToday = S.route === "today" && S.rec && S.rec.activity.id === id;
      const plan = D().plans.active, cur = plan && E.currentPlanDay(plan);
      if (!onToday && !(S.route === "plans" && cur && cur.activityId === id)) S.ui.sheet = { type: "activity", id };
      render();
      document.querySelector('[data-form="complete"]')?.scrollIntoView({ block: "center" });
    },
    "show-complete": (el) => { S.ui.completing = el.dataset.id; S.ui.picks = {}; render(); document.querySelector('[data-form="complete"]')?.scrollIntoView({ block: "center" }); },
    "cancel-complete": () => { S.ui.completing = null; render(); },
    "save-activity": (el) => {
      const j = D().journal, id = el.dataset.id;
      j.saved = j.saved.includes(id) ? j.saved.filter((x) => x !== id) : [...j.saved, id];
      store.save("journal"); toast(j.saved.includes(id) ? "Saved to Explore" : "Removed from saved");
    },
    "do-today": (el) => { const a = actById(el.dataset.id); if (a) { setToday(a); S.ui.sheet = null; go("today"); toast("Set as today's activity"); } },
    "another-idea": () => {
      if (S.rec.fallback) { toast("There's one everyday idea for this age for now."); return; }
      const r = E.recommend(LS.ACTIVITIES, D().profile, D().journal, U.todayKey(), { exclude: [S.rec.activity.id, ...(S.ui.seen || [])], salt: U.uid() });
      S.ui.seen = [...(S.ui.seen || []), S.rec.activity.id].slice(-20);
      if (r.fallback) { S.ui.seen = []; toast("You've seen all the matches for today. Starting over."); }
      setToday(r.activity, r.alternatives); render();
    },
    "shorter-idea": () => {
      const r = E.recommend(LS.ACTIVITIES, D().profile, D().journal, U.todayKey(), { maxDuration: 5, exclude: [S.rec.activity.id], salt: U.uid() });
      if (r.fallback) { toast("No 5-minute activities fit right now"); return; }
      setToday(r.activity, r.alternatives); render();
    },
    "translate-say": (el) => translateSay(el.dataset.id),

    "explore-cat": (el) => { S.ui.explore.cat = el.dataset.cat; S.ui.explore.q = ""; if (S.route !== "explore") go("explore"); else render(); },
    "explore-agefit": () => { S.ui.explore.ageFit = !S.ui.explore.ageFit; render(); },

    "coach-scenario": (el) => coachSend(LS.COACH_SCENARIOS[Number(el.dataset.i)].prompt),
    "coach-stop": () => S.abort && S.abort.abort(),
    "coach-new": () => { D().coach.currentId = null; store.save("coach"); render(); },
    "coach-open": (el) => { D().coach.currentId = el.dataset.id; store.save("coach"); render(); },
    "coach-delete": (el) => { const c = D().coach; c.conversations = c.conversations.filter((x) => x.id !== el.dataset.id); store.save("coach"); render(); },
    "mem-del": (el) => { const c = D().coach; c.memory = c.memory.filter((m) => m.id !== el.dataset.id); store.save("coach"); render(); },

    "school-new": () => { S.ui.schoolNew = true; S.ui.schoolError = ""; render(); },
    "school-cancel": () => { S.ui.schoolNew = false; S.ui.schoolDraft = null; S.ui.schoolError = ""; render(); },
    "school-open": (el) => { S.ui.schoolOpen = el.dataset.id; if (S.route !== "school") { S.route = "school"; } render(); window.scrollTo(0, 0); },
    "school-back": () => { S.ui.schoolOpen = null; render(); },
    "school-done": (el) => { const x = D().school.assignments.find((a) => a.id === el.dataset.id); if (x) { x.done = !x.done; store.save("school"); toast(x.done ? "Marked finished. Well done, team!" : "Marked as not done"); } },
    "school-delete": (el) => { D().school.assignments = D().school.assignments.filter((a) => a.id !== el.dataset.id); store.save("school"); S.ui.schoolOpen = null; toast("Deleted"); },
    "sheet-gen": (el) => newPractice(el.dataset.kind, S.ui.sheetLevel),
    "sheet-new": () => newPractice(S.ui.practice.kind, S.ui.practice.level),
    "sheet-level": (el) => { S.ui.sheetLevel = Number(el.dataset.level) || null; if (S.ui.practice) newPractice(S.ui.practice.kind, S.ui.sheetLevel); else render(); },
    "sheet-download": async () => {
      const pr = S.ui.practice;
      let blob;
      try { blob = await practicePng(pr); } catch (e) { toast("Couldn't make the picture. Take a screenshot instead."); return; }
      // Without a save dialog, show the picture itself: on phones, press and hold it to save.
      const showPicture = () => { if (pr.pngUrl) URL.revokeObjectURL(pr.pngUrl); pr.pngUrl = URL.createObjectURL(blob); render(); };
      const name = { count: "counting", trace: "tracing", pattern: "patterns", colour: "colouring" }[pr.kind] || "practice";
      if (await offerFile(`littlesteps-${name}-sheet.png`, blob, showPicture)) toast("Saved. Open it from Photos or Downloads to print.");
    },

    "habit-toggle": (el) => {
      const h = D().habits, k = el.dataset.date, id = el.dataset.id;
      const day = h.logs[k] || [];
      h.logs[k] = day.includes(id) ? day.filter((x) => x !== id) : [...day, id];
      if (!h.logs[k].length) delete h.logs[k];
      store.save("habits"); render();
    },
    "habit-delete": (el) => { const h = D().habits; h.list = h.list.filter((x) => x.id !== el.dataset.id); store.save("habits"); render(); },

    "plan-start": (el) => {
      const pl = D().plans;
      if (pl.active) pl.history.push(pl.active);
      pl.active = E.buildPlan(LS.ACTIVITIES, el.dataset.goal, D().profile, Number(el.dataset.len), U.todayKey());
      store.save("plans"); render(); window.scrollTo(0, 0); toast("Plan started. Day 1 is ready.");
    },
    "plan-skip": (el) => { const d = D().plans.active.days.find((x) => x.day === Number(el.dataset.day)); if (d) { d.status = "skipped"; store.save("plans"); render(); } },
    "plan-swap": (el) => { const d = D().plans.active.days.find((x) => x.day === Number(el.dataset.day)); if (d && d.altId) { [d.activityId, d.altId] = [d.altId, d.activityId]; store.save("plans"); render(); } },
    "plan-pause": () => { D().plans.active.paused = true; store.save("plans"); render(); },
    "plan-resume": () => { D().plans.active = E.resumePlan(D().plans.active, U.todayKey()); store.save("plans"); render(); },
    "plan-restart": () => { const pl = D().plans, old = pl.active; pl.history.push(old); pl.active = E.buildPlan(LS.ACTIVITIES, old.goalId, D().profile, old.length, U.todayKey()); store.save("plans"); render(); toast("Fresh start. Your earlier progress is kept in Past plans."); },
    "plan-end": () => { const pl = D().plans; pl.history.push(pl.active); pl.active = null; store.save("plans"); render(); },

    "note-del": (el) => { const j = D().journal; j.notes = j.notes.filter((n) => n.id !== el.dataset.id); store.save("journal"); render(); },
    "weekly-del": (el) => { const j = D().journal; j.weekly = j.weekly.filter((w) => w.week !== el.dataset.week); store.save("journal"); render(); },

    "export-data": () => {
      const json = JSON.stringify(store.exportAll(), null, 2);
      offerFile(`littlesteps-export-${U.todayKey()}.json`, json, () => { S.ui.exportText = json; render(); });
    },
    "delete-ask": () => { S.ui.sheet = { type: "confirm-delete" }; render(); },
    "delete-confirm": async () => { await store.wipe(); S.ui = Object.assign(S.ui, { sheet: null, obStep: 0, draft: {}, schoolOpen: null, exportText: "" }); S.rec = null; S.route = "today"; render(); },
    copy: (el) => { const from = el.dataset.textFrom; copyText(from ? document.getElementById(from).value : el.dataset.text, from); },

    "fb-star": (el) => {
      const d = S.ui.fb.draft, part = el.dataset.part, v = Number(el.dataset.value);
      if (part === "overall") d.overall = v;
      else if (d.parts[part] === v) delete d.parts[part]; // tapping the same star again clears it
      else d.parts[part] = v;
      S.ui.fb.error = ""; render();
    },
    "fb-notused": (el) => { delete S.ui.fb.draft.parts[el.dataset.part]; render(); },
    "fb-edit": () => { const fb = S.ui.fb, m = E.sanitizeFeedback(fb.mine); fb.draft = { overall: m.overall || 0, parts: { ...m.parts }, comment: m.comment }; fb.editing = true; render(); window.scrollTo(0, 0); },
    "fb-cancel": () => { S.ui.fb.editing = false; S.ui.fb.error = ""; render(); },
    "fb-refresh": () => { S.ui.fb.all = null; render(); loadAllFeedback(); },
    // Owner only. The access rules also mean nobody else could read the feedback to put in it.
    "fb-csv": async () => {
      const fb = S.ui.fb;
      if (!(await store.isOwner()) || !fb.all) return;
      const csv = E.feedbackCsv(fb.all, fb.people || {});
      if (await offerFile(`littlesteps-feedback-${U.todayKey()}.csv`, csv, () => { fb.csvText = csv; render(); })) toast("Spreadsheet saved");
    },
  };

  const FORMS = {
    "ob-step": (form) => {
      const f = Object.fromEntries(new FormData(form).entries());
      Object.assign(S.ui.draft, f);
      if (S.ui.obStep === 1 && (S.ui.draft.ageMode || "dob") === "dob" && !S.ui.draft.dob) return;
      if (S.ui.obStep >= 4) return finishOnboarding();
      S.ui.obStep += 1; render(); window.scrollTo(0, 0);
    },
    complete: (form) => recordCompletion(form.dataset.id, form.dataset.ctx || "", form),
    coach: (form) => { const v = form.q.value; form.q.value = ""; coachSend(v); },
    "mem-add": (form) => { const t = form.text.value.trim().slice(0, 200); if (!t) return; D().coach.memory.push({ id: U.uid(), text: t }); store.save("coach"); render(); },
    "school-add": (form, ev) => schoolCreate(form, (ev.submitter && ev.submitter.value) || "template"),
    "check-add": (form) => { const x = D().school.assignments.find((a) => a.id === form.dataset.id), t = form.text.value.trim().slice(0, 140); if (x && t) { x.checklist.push({ text: t, done: false }); store.save("school"); render(); } },
    "habit-add": (form) => {
      const name = form.name.value.trim().slice(0, 60); if (!name) return;
      const steps = form.steps.value.split(",").map((s) => s.trim()).filter(Boolean).slice(0, 8);
      D().habits.list.push({ id: "c-" + U.uid(), name, when: "", steps, on: true, custom: true });
      store.save("habits"); render();
    },
    "fb-submit": async (form) => {
      const fb = S.ui.fb, d = fb.draft;
      d.comment = form.comment.value;
      if (!d.overall) { fb.error = "Please choose an overall rating (1 to 5 stars) before sending."; render(); return; }
      const entry = { ...E.sanitizeFeedback({ ...d, at: new Date().toISOString() }), app: LS.config.productName, version: 1 };
      fb.busy = true; render();
      fb.savedTo = await store.submitFeedback(entry);
      Object.assign(fb, { busy: false, mine: entry, editing: false, error: "", draft: { parts: {}, overall: 0, comment: "" } });
      render(); window.scrollTo(0, 0);
      toast(fb.savedTo === "account" ? "Thank you! Your feedback was sent." : "Saved. Copy it to send it.");
      if (fb.owner) loadAllFeedback();
    },
    "plan-review": (form) => { const t = form.text.value.trim().slice(0, 800); if (!t) return; D().plans.active.reviews[form.dataset.day] = t; store.save("plans"); render(); toast("Review saved"); },
    "note-add": (form) => { const t = form.text.value.trim().slice(0, 1000); if (!t) return; D().journal.notes.push({ id: U.uid(), date: U.todayKey(), text: t }); store.save("journal"); render(); },
    "weekly-add": (form) => {
      const t = form.text.value.trim().slice(0, 800); if (!t) return;
      const wk = U.weekKeys(U.todayKey())[0], j = D().journal;
      j.weekly = j.weekly.filter((w) => w.week !== wk); j.weekly.push({ week: wk, text: t });
      store.save("journal"); render(); toast("Reflection saved");
    },
    "profile-save": (form) => {
      const f = Object.fromEntries(new FormData(form).entries()), p = D().profile, c = p.child;
      c.nickname = (f.nickname || c.nickname).trim().slice(0, 40);
      if (f.dob) c.dob = f.dob;
      if (f.ageMonths) { c.ageMonths = U.clamp(Number(f.ageMonths), 12, 108); c.ageRecorded = U.todayKey(); }
      c.duration = Number(f.duration) || c.duration; c.schoolStage = f.schoolStage; c.language = f.language;
      c.challenges = (f.challenges || "").trim().slice(0, 500); c.adaptations = (f.adaptations || "").trim().slice(0, 500);
      p.parentName = (f.parentName || "").trim().slice(0, 40);
      if (S.ui.pfInterests) c.interests = S.ui.pfInterests;
      if (S.ui.pfGoals) p.goals = S.ui.pfGoals;
      p.settings = p.settings || {};
      p.settings.reminders = { school: !!f["rm-school"], weekly: !!f["rm-weekly"], habits: !!f["rm-habits"] };
      S.ui.pfInterests = null; S.ui.pfGoals = null; S.rec = null;
      store.save("profile"); toast("Profile saved");
    },
  };

  const CHANGES = {
    "pick-category": (el) => { if (!el.value) return; const r = E.recommend(LS.ACTIVITIES, D().profile, D().journal, U.todayKey(), { category: el.value, exclude: [S.rec.activity.id], salt: U.uid() }); if (r.fallback) { toast("Nothing in that area fits right now"); return; } setToday(r.activity, r.alternatives); render(); },
    "explore-dur": (el) => { S.ui.explore.dur = el.value; render(); },
    "coach-share": (el) => { D().coach.shareProfile = el.checked; store.save("coach"); },
    "check-toggle": (el) => { const x = D().school.assignments.find((a) => a.id === el.dataset.id); if (x) { x.checklist[Number(el.dataset.i)].done = el.checked; store.save("school"); el.closest(".check").classList.toggle("done", el.checked); } },
    "habit-onoff": (el) => { const x = D().habits.list.find((h) => h.id === el.dataset.id); if (x) { x.on = el.checked; store.save("habits"); render(); } },
  };

  let inputTimer;
  function bind() {
    document.addEventListener("click", (ev) => {
      const el = ev.target.closest("[data-act]");
      if (!el || !H[el.dataset.act]) return;
      if (el.dataset.act === "backdrop" && ev.target !== el) return;
      ev.preventDefault();
      H[el.dataset.act](el, ev);
    });
    document.addEventListener("submit", (ev) => {
      const form = ev.target.closest("[data-form]");
      if (!form || !FORMS[form.dataset.form]) return;
      ev.preventDefault();
      FORMS[form.dataset.form](form, ev);
    });
    document.addEventListener("change", (ev) => { const el = ev.target.closest("[data-change]"); if (el && CHANGES[el.dataset.change]) CHANGES[el.dataset.change](el); });
    document.addEventListener("input", (ev) => {
      const el = ev.target;
      if (el.dataset.input === "fb-comment") S.ui.fb.draft.comment = el.value;
      if (el.dataset.input === "explore-q") {
        S.ui.explore.q = el.value;
        clearTimeout(inputTimer);
        inputTimer = setTimeout(() => { const pos = el.selectionStart; render(); const n = document.getElementById("explore-q"); if (n) { n.focus(); n.setSelectionRange(pos, pos); } }, 250);
      }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && S.ui.sheet) H["close-sheet"]();
      if (ev.key === "Enter" && !ev.shiftKey && ev.target.id === "coach-input") { ev.preventDefault(); ev.target.form.requestSubmit(); }
    });
    store.onChange(render);
    addEventListener("pagehide", () => store.flushNow());
    document.addEventListener("visibilitychange", () => { if (document.visibilityState === "hidden") store.flushNow(); });
    window.addEventListener("hashchange", () => { const h = location.hash.slice(1); if (ROUTES.includes(h) && h !== S.route) go(h); });
  }

  async function initAI() {
    const c = globalThis.claude;
    if (!c || typeof c.use !== "function") { S.ai.reason = "Open this app on claude.ai for live AI answers"; return; }
    const [sample, downloads] = await Promise.all([c.use("sample").catch(() => null), c.use("downloads").catch(() => null)]);
    S.ai.sample = sample; S.ai.downloads = downloads;
    if (sample) { try { const lim = await sample.limits(); S.ai.images = lim && lim.images ? lim.images.mediaTypes : null; } catch (e) { S.ai.images = null; } }
    else S.ai.reason = "Live AI answers aren't available in this view";
    if (S.ready) render();
  }

  async function start() {
    bind();
    render();
    const h = (location.hash || "").replace("#", "");
    if (ROUTES.includes(h)) S.route = h;
    initAI();
    await store.init();
    S.ready = true;
    render();
    if (S.route === "feedback") loadFeedback();
  }

  LS.app = { S, actById, months, todayRec, translateLang, render, go, H, FORMS };
  if (typeof document !== "undefined") {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
  }
})();
