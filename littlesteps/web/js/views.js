// Screen renderers. Each returns an HTML string built only from escaped values.
(function () {
  const LS = (globalThis.LS = globalThis.LS || {});
  const { esc, icon, brandMark, heroArt, cat, catPill, notice, actCard, ring, activityBody, completeForm } = LS.ui;
  const U = LS.util, E = LS.engine;
  const D = () => LS.store.data;
  const S = () => LS.app.S;
  const A = (id) => LS.app.actById(id);

  const NAV = [
    { id: "today", label: "Today", icon: "sun", main: true },
    { id: "explore", label: "Explore", icon: "compass", main: true },
    { id: "coach", label: "Coach", icon: "chat", main: true },
    { id: "school", label: "School", icon: "school", main: true },
    { id: "habits", label: "Habits & Yoga", icon: "leaf", desc: "Routine cards and a gentle weekly tracker" },
    { id: "plans", label: "Learning Plans", icon: "route", desc: "7 or 30 days of small steps toward one goal" },
    { id: "growth", label: "Growth Journey", icon: "sprout", desc: "What you've explored, notes and reflections" },
    { id: "resources", label: "Parent Resources", icon: "book", desc: "Short guides and helplines" },
    { id: "profile", label: "Profile & Settings", icon: "user", desc: "Child profile, privacy, export and delete" },
    { id: "feedback", label: "Feedback", icon: "star", desc: "Rate the app and tell us what to improve" },
  ];

  function layout(content) {
    const s = S(), cfg = LS.config, route = s.route;
    const p = D().profile, months = LS.app.months();
    const moreActive = !NAV.find((n) => n.id === route && n.main);
    return `<div class="shell">
      <nav class="sidebar" aria-label="Main">
        <div class="brand">${brandMark()}<div>${esc(cfg.productName)}<small>${esc(cfg.productSubtitle)}</small></div></div>
        ${NAV.map((n) => `<button data-act="nav" data-route="${n.id}" ${route === n.id ? 'aria-current="page"' : ""}>${icon(n.icon)}${esc(n.label)}</button>`).join("")}
      </nav>
      <main class="main" id="main">
        <div class="topbar">
          <div class="brand">${brandMark()}<div>${esc(cfg.productName)}<small>${esc(cfg.productSubtitle)}</small></div></div>
          ${p ? `<button class="child-chip" data-act="nav" data-route="profile">${icon("user")}${esc(p.child.nickname)} · ${esc(E.ageShort(months))}</button>` : ""}
        </div>
        ${LS.store.status ? notice("warn", "", LS.store.status) : ""}
        ${p && p.sample ? `<div class="notice info">${icon("info")}<div><strong>You're viewing a sample family.</strong><span>Everything here is example data. </span><button class="btn small" data-act="sample-exit" style="margin-top:6px">Set up for my child</button></div></div>` : ""}
        ${content}
      </main>
      <nav class="bottom-nav" aria-label="Main">
        ${NAV.filter((n) => n.main).map((n) => `<button data-act="nav" data-route="${n.id}" ${route === n.id ? 'aria-current="page"' : ""}>${icon(n.icon)}${esc(n.label)}</button>`).join("")}
        <button data-act="open-more" ${moreActive ? 'aria-current="page"' : ""}>${icon("more")}More</button>
      </nav>
      ${sheet()}
      ${s.ui.toast ? `<div class="toast" role="status">${esc(s.ui.toast)}</div>` : ""}
    </div>`;
  }

  // ---------- Sheets ----------
  function sheet() {
    const sh = S().ui.sheet;
    if (!sh) return "";
    let head = "", body = "";
    if (sh.type === "more") {
      head = "<h2>More</h2>";
      body = `<div class="menu-list">${NAV.filter((n) => !n.main).map((n) => `<button data-act="nav" data-route="${n.id}">${icon(n.icon)}<span>${esc(n.label)}<small>${esc(n.desc)}</small></span></button>`).join("")}</div>`;
    } else if (sh.type === "activity") {
      const a = A(sh.id);
      if (!a) return "";
      const saved = D().journal.saved.includes(a.id);
      head = `<div class="stack" style="gap:4px">${catPill(a.category)}<h2>${esc(a.title)}</h2></div>`;
      body = `${activityBody(a, LS.app.months(), { versionTab: S().ui.versionTab, translate: LS.app.translateLang() })}
        ${S().ui.completing === a.id ? completeForm(a, "sheet") : `<div class="row">
          <button class="btn primary" data-act="start-activity" data-id="${esc(a.id)}">${icon("play")}Start</button>
          <button class="btn" data-act="show-complete" data-id="${esc(a.id)}">${icon("check")}Mark done</button>
          <button class="btn" data-act="do-today" data-id="${esc(a.id)}">${icon("sun")}Make it today's tip</button>
          <button class="btn ghost" data-act="save-activity" data-id="${esc(a.id)}">${icon("bookmark")}${saved ? "Saved" : "Save"}</button></div>`}`;
    } else if (sh.type === "focus") {
      // Play guide: Get ready -> Start like this -> each step -> Finish. Screens are 0..n+2.
      const a = A(sh.id);
      if (!a) return "";
      const g = E.playGuide(a, D().profile.child.nickname), n = g.steps.length, total = n + 3, i = U.clamp(sh.step, 0, total - 1);
      const sayBox = (text, label) => text ? `<div class="guide-say"><span class="eyebrow">${esc(label || "Say")}</span><q>${esc(text)}</q></div>` : "";
      const help = sh.help ? `<div class="why">${esc(sh.help === "easier" ? a.easier : sh.help === "harder" ? a.harder : g.stuck)}</div>` : "";
      const helpBtns = `<div class="chips guide-help">${[["easier", "Too hard?"], ["harder", "Too easy?"], ["stuck", "Losing interest?"]].map(([k, l]) => `<button class="chip" data-act="focus-help" data-help="${k}" aria-pressed="${sh.help === k}">${esc(l)}</button>`).join("")}</div>${help}`;
      let label, content;
      if (i === 0) {
        const adapt = E.adaptForAge(a, LS.app.months());
        const got = sh.got || [];
        label = "Get ready";
        content = `<p class="guide-tip">${icon("clock")}<span>About ${a.duration} minutes</span></p>
          ${a.materials.length && !/^none$/i.test(a.materials[0]) ? `<div class="stack" style="gap:6px"><span class="eyebrow">You'll need</span>${a.materials.map((m, k) => `<button class="guide-item" data-act="focus-got" data-k="${k}" aria-pressed="${got.includes(k)}">${icon("check")}<span>${esc(m)}</span></button>`).join("")}</div>` : ""}
          <div class="stack" style="gap:6px"><span class="eyebrow">Set up</span><p class="guide-do">${esc(g.setup)}</p></div>
          ${adapt.note ? notice("calm", "", adapt.note, "info") : ""}
          ${a.safety ? notice("warn", "Safety", a.safety, "shield") : ""}`;
      } else if (i === 1) {
        label = "Start like this";
        content = `<p class="guide-do">Get down to your child's eye level, smile and say:</p>${sayBox(g.invite, "Say")}
          <p class="muted small">If they say no, that's okay. Try again later, or start playing yourself. Children often join in when they see you having fun.</p>`;
      } else if (i <= n + 1) {
        const st = g.steps[i - 2];
        label = `Step ${i - 1} of ${n}`;
        content = `<p class="guide-do">${esc(st.do)}</p>${sayBox(st.say)}
          ${st.tip ? `<p class="guide-tip">${icon("info")}<span>${esc(st.tip)}</span></p>` : ""}${helpBtns}`;
      } else {
        label = "Finish";
        content = `<p class="guide-do">End while it's still fun. Look at your child and say:</p>${sayBox(g.wrap)}
          <div class="stack" style="gap:6px"><span class="eyebrow">Ask them</span><p>${esc(a.reflection)}</p></div>
          ${a.followUp ? `<p class="muted small">Next time: ${esc(a.followUp)}</p>` : ""}`;
      }
      head = `<div class="stack" style="gap:2px"><span class="eyebrow">${esc(label)}</span><h2>${esc(a.title)}</h2></div>`;
      body = `<div class="progress-dots" aria-label="${esc(label)}">${Array.from({ length: total }, (_, k) => `<i class="${k <= i ? "on" : ""}"></i>`).join("")}</div>
        <div class="stack guide" data-testid="guide-screen">${content}</div>
        <div class="row spread">
          <button class="btn" data-act="focus-step" data-dir="-1" ${i === 0 ? "disabled" : ""}>${icon("arrowL")}Back</button>
          ${i === total - 1 ? `<button class="btn primary" data-act="focus-finish" data-id="${esc(a.id)}">${icon("check")}We did it</button>` : `<button class="btn primary" data-act="focus-step" data-dir="1">${i === 0 ? "I'm ready" : i === 1 ? "Let's play" : "Next"}${icon("arrowR")}</button>`}
        </div>`;
    } else if (sh.type === "confirm-delete") {
      head = "<h2>Delete everything?</h2>";
      body = `<p>This permanently deletes your child profile, activity history, notes, plans, habits, school assignments and coach conversations${LS.store.mode === "cloud" ? " from your private space in this app" : " from this browser"}. It can't be undone.</p>
        <p class="muted small">Want a copy first? Use “Export my data” on the Profile page.</p>
        <div class="row"><button class="btn danger" data-act="delete-confirm">${icon("trash")}Delete everything</button><button class="btn" data-act="close-sheet">Keep my data</button></div>`;
    }
    return `<div class="sheet-backdrop" data-act="backdrop"><div class="sheet" role="dialog" aria-modal="true">
      <div class="sheet-head">${head}<button class="icon-btn" data-act="close-sheet" aria-label="Close">${icon("x")}</button></div>${body}</div></div>`;
  }

  // ---------- Onboarding ----------
  function onboarding() {
    const s = S(), step = s.ui.obStep || 0, d = s.ui.draft, cfg = LS.config;
    const dots = `<div class="progress-dots" aria-label="Step ${step} of 4">${[1, 2, 3, 4].map((k) => `<i class="${k <= step ? "on" : ""}"></i>`).join("")}</div>`;
    const multi = (group, options, selected) => `<div class="chips">${options.map(([v, l]) => `<button type="button" class="chip" data-act="toggle-chip" data-group="${group}" data-value="${esc(v)}" aria-pressed="${(selected || []).includes(v)}">${esc(l)}</button>`).join("")}</div>`;
    const nav = (label = "Continue") => `<div class="row spread"><button type="button" class="btn ghost" data-act="ob-back">${icon("arrowL")}Back</button><button class="btn primary" type="submit">${label}${icon("arrowR")}</button></div>`;
    let body = "";
    if (step === 0) {
      body = `${heroArt()}
        <div class="stack"><h1>${esc(cfg.productName)}</h1><p class="muted" style="font-size:1.1rem">${esc(cfg.tagline)}</p></div>
        <div class="values">
          <div><span class="ic bg-blue">${icon("sun")}</span><p><strong>One small activity a day.</strong> Ten minutes of play with clear steps, the words to use, and why it matters.</p></div>
          <div><span class="ic bg-mint">${icon("chat")}</span><p><strong>A calm coach for tricky moments.</strong> Tantrums, sleep, screens, school worries. Practical, kind and never judgemental.</p></div>
          <div><span class="ic bg-peach">${icon("school")}</span><p><strong>School made simpler.</strong> Turn a school note into a checklist your child can lead.</p></div>
        </div>
        <div class="stack"><button class="btn primary block" data-act="ob-start">Set up for my child${icon("arrowR")}</button><button class="btn block" data-act="ob-sample">Look around with a sample family</button></div>
        <p class="muted small">${icon("lock").replace("<svg", '<svg style="width:14px;height:14px;vertical-align:-2px"')} We only ask what's needed. ${LS.store.mode === "cloud" ? "Your family's information is saved privately to your account in this app. Others you share the app with can't see it." : "Your information stays in this browser."} No photos, recordings or school names required.</p>`;
    } else if (step === 1) {
      body = `${dots}<form class="stack" data-form="ob-step"><h2>About your child</h2>
        <label class="field">Child's nickname<input type="text" id="ob-nickname" name="nickname" required maxlength="40" value="${esc(d.nickname || "")}" placeholder="e.g. Chiku"></label>
        <fieldset class="stack" style="border:0;padding:0;margin:0"><legend class="eyebrow" style="margin-bottom:6px">Age</legend>
          <div class="tabs" role="tablist">${["dob", "age"].map((k) => `<button type="button" role="tab" aria-selected="${(d.ageMode || "dob") === k}" data-act="ob-agemode" data-mode="${k}">${k === "dob" ? "Date of birth" : "Age"}</button>`).join("")}</div>
          ${(d.ageMode || "dob") === "dob"
            ? `<label class="field">Date of birth<input type="date" id="ob-dob" name="dob" required max="${U.todayKey()}" min="${U.addDays(U.todayKey(), -9 * 366)}" value="${esc(d.dob || "")}"></label>`
            : `<div class="row" style="flex-wrap:nowrap"><label class="field" style="flex:1">Years<input type="number" id="ob-years" name="years" min="1" max="8" required value="${esc(d.years ?? "")}"></label><label class="field" style="flex:1">Months<input type="number" id="ob-months" name="months" min="0" max="11" value="${esc(d.months ?? 0)}"></label></div>`}
        </fieldset>
        <label class="field">Your name <span class="hint">Optional. Used for a friendly greeting.</span><input type="text" id="ob-parent" name="parentName" maxlength="40" value="${esc(d.parentName || "")}"></label>
        ${nav()}</form>`;
    } else if (step === 2) {
      body = `${dots}<form class="stack" data-form="ob-step"><h2>What does ${esc(d.nickname || "your child")} enjoy?</h2>
        <p class="muted">We'll lean activities toward these. Pick any.</p>
        ${multi("interests", cfg.interests.map((i) => [i, i[0].toUpperCase() + i.slice(1)]), d.interests)}
        <h3>How much time most days?</h3>
        <div class="chips">${cfg.durations.map((m) => `<button type="button" class="chip" data-act="ob-duration" data-value="${m}" aria-pressed="${(d.duration || 10) === m}">${m} minutes</button>`).join("")}</div>
        <p class="muted small">Ten minutes is a lovely place to start. You can change it any time.</p>
        ${nav()}</form>`;
    } else if (step === 3) {
      body = `${dots}<form class="stack" data-form="ob-step"><h2>What would you like help with?</h2>
        ${multi("goals", LS.PLAN_GOALS.map((g) => [g.id, g.name]), d.goals)}
        <label class="field">School stage<select id="ob-stage" name="schoolStage">${cfg.schoolStages.map((x) => `<option ${d.schoolStage === x ? "selected" : ""}>${esc(x)}</option>`).join("")}</select></label>
        <label class="field">Preferred language for tips and coaching<select id="ob-lang" name="language">${cfg.languages.map((x) => `<option ${(d.language || "English") === x ? "selected" : ""}>${esc(x)}</option>`).join("")}</select></label>
        ${nav()}</form>`;
    } else {
      body = `${dots}<form class="stack" data-form="ob-step"><h2>Anything else? <span class="muted" style="font-size:1rem">(optional)</span></h2>
        <label class="field">Current routines or challenges<span class="hint">e.g. "Bedtime takes long", "Clingy at drop-off". The coach uses this only if you allow it.</span><textarea id="ob-challenges" name="challenges" maxlength="500">${esc(d.challenges || "")}</textarea></label>
        <label class="field">Accessibility or activity adaptations<span class="hint">e.g. "Uses a wheelchair", "Sensitive to loud sounds".</span><textarea id="ob-adapt" name="adaptations" maxlength="500">${esc(d.adaptations || "")}</textarea></label>
        ${nav("Finish")}</form>`;
    }
    return `<div class="onboard">${step ? `<div class="brand">${brandMark()}<div>${esc(cfg.productName)}</div></div>` : ""}${body}</div>`;
  }

  // ---------- Today ----------
  function today() {
    const s = S(), p = D().profile, j = D().journal, tk = U.todayKey();
    const rec = LS.app.todayRec();
    const a = rec.activity;
    const doneToday = j.completions.filter((c) => c.date === tk);
    const isDone = doneToday.some((c) => c.activityId === a.id);
    const hour = new Date().getHours();
    const hello = hour < 12 ? "Good morning" : hour < 17 ? "Good afternoon" : "Good evening";
    const plan = D().plans.active, pday = plan && !plan.paused ? E.currentPlanDay(plan, tk) : null;
    const saved = j.saved.includes(a.id);
    const week = U.weekKeys(tk);
    const doneDays = new Set(j.completions.map((c) => c.date));

    return `
      <section class="greet stack" style="gap:4px">
        <h1>${esc(hello)}${p.parentName ? ", " + esc(p.parentName) : ""}</h1>
        <p class="muted">${esc(p.child.nickname)} is ${esc(E.ageLabel(rec.months))}. Today's theme: <strong>${esc(rec.theme.label)}</strong>.</p>
      </section>
      ${reminders()}
      <article class="card hero" aria-labelledby="tip-title">
        <div class="tip-head">
          <div class="row spread"><span class="eyebrow">Today's activity</span>${catPill(a.category)}</div>
          <h2 class="tip-title" id="tip-title">${esc(a.title)}</h2>
          ${rec.fallback ? (rec.months != null && rec.months < 21 ? notice("info", "Activities start at age 2", "Until then, talking, singing, reading and playing together are what matter most. Here is one everyday idea to enjoy.") : notice("info", "", "Showing a simple everyday activity while we find the best match.")) : ""}
        </div>
        ${isDone ? notice("calm", "Done today", "Lovely work. Your note is saved in Growth Journey.", "check") : ""}
        ${activityBody(a, rec.months, { versionTab: s.ui.versionTab, translate: LS.app.translateLang() })}
        ${s.ui.completing === a.id ? completeForm(a, "today") : `
        <div class="stack">
          <div class="row">
            <button class="btn primary" data-act="start-activity" data-id="${esc(a.id)}">${icon("play")}Start activity</button>
            ${isDone ? "" : `<button class="btn" data-act="show-complete" data-id="${esc(a.id)}">${icon("check")}Mark done</button>`}
            <button class="btn ghost" data-act="save-activity" data-id="${esc(a.id)}">${icon("bookmark")}${saved ? "Saved" : "Save"}</button>
          </div>
          <hr class="sep">
          <div class="row">
            <button class="btn small" data-act="another-idea">${icon("refresh")}Another idea</button>
            <button class="btn small" data-act="shorter-idea">${icon("clock")}A 5-minute one</button>
            <select id="cat-pick" data-change="pick-category" style="width:auto;min-height:36px;padding:4px 10px;font-size:.9rem" aria-label="Choose an area">
              <option value="">Choose an area…</option>${LS.CATEGORIES.map((c) => `<option value="${c.id}">${esc(c.name)}</option>`).join("")}
            </select>
          </div>
        </div>`}
      </article>
      ${pday ? planTodayCard(plan, pday) : ""}
      <section class="card">
        <div class="section-title"><h3>This week</h3><button class="btn ghost small" data-act="nav" data-route="growth">History</button></div>
        <div class="week">${week.map((k) => `<div class="d"><span>${"MTWTFSS"[week.indexOf(k)]}</span><span class="dot ${doneDays.has(k) ? "on" : ""} ${k === tk ? "today" : ""}">${doneDays.has(k) ? icon("check") : ""}</span></div>`).join("")}</div>
        <p class="muted small">Some days will be busy. Any day you play together counts. There's nothing to catch up on.</p>
      </section>
      ${rec.alternatives && rec.alternatives.length ? `<section class="stack"><h3>Other ideas for today</h3><div class="act-list">${rec.alternatives.map(actCard).join("")}</div></section>` : ""}`;
  }

  function planTodayCard(plan, day) {
    const a = A(day.activityId);
    if (!a) return "";
    return `<section class="card soft"><div class="row spread"><span class="eyebrow">Your plan · Day ${day.day} of ${plan.length}</span><span class="pill mint">${esc(plan.goalName)}</span></div>
      <h3>${esc(a.title)}</h3><p class="muted">${esc(a.objective)}</p>
      <div class="row"><button class="btn small" data-act="open-activity" data-id="${esc(a.id)}">Open</button><button class="btn ghost small" data-act="nav" data-route="plans">See plan</button></div></section>`;
  }

  function reminders() {
    const p = D().profile, r = (p.settings && p.settings.reminders) || {}, tk = U.todayKey();
    const out = [];
    if (r.school !== false) {
      for (const as of D().school.assignments) {
        if (as.done || !as.dueDate) continue;
        const days = U.daysBetween(tk, as.dueDate);
        if (days >= 0 && days <= 2) out.push(`<button class="notice warn" style="border:0;text-align:left;cursor:pointer" data-act="school-open" data-id="${esc(as.id)}">${icon("school")}<div><strong>${esc(as.title)}</strong><span>Due ${days === 0 ? "today" : days === 1 ? "tomorrow" : "in 2 days"}. ${as.checklist.filter((c) => c.done).length} of ${as.checklist.length} steps ready.</span></div></button>`);
      }
    }
    if (r.weekly !== false && new Date().getDay() === 0) {
      const wk = U.weekKeys(tk)[0];
      if (!D().journal.weekly.some((w) => w.week === wk)) out.push(`<button class="notice info" style="border:0;text-align:left;cursor:pointer" data-act="nav" data-route="growth">${icon("calendar")}<div><strong>Weekly reflection</strong><span>When you have two minutes, note what went well this week.</span></div></button>`);
    }
    if (r.habits) {
      const logged = (D().habits.logs[tk] || []).length;
      if (!logged && new Date().getHours() >= 17) out.push(`<button class="notice calm" style="border:0;text-align:left;cursor:pointer" data-act="nav" data-route="habits">${icon("leaf")}<div><strong>Habits</strong><span>If you practised any routines today, you can tick them off.</span></div></button>`);
    }
    return out.length ? `<section class="reminders" aria-label="Reminders">${out.join("")}</section>` : "";
  }

  // ---------- Explore ----------
  function explore() {
    const s = S(), f = s.ui.explore, months = LS.app.months();
    const list = E.searchActivities(LS.ACTIVITIES, { q: f.q, category: f.cat, months: f.ageFit ? months : null, maxDuration: f.dur ? Number(f.dur) : 0 });
    const counts = Object.fromEntries(LS.CATEGORIES.map((c) => [c.id, LS.ACTIVITIES.filter((a) => a.category === c.id).length]));
    const saved = D().journal.saved.map(A).filter(Boolean);
    return `
      <section class="stack"><h1>Explore development</h1><p class="muted">${LS.ACTIVITIES.length} play-based activities across nine areas of growth.</p></section>
      <div class="stack">
        <input type="search" id="explore-q" placeholder="Search: rhyme, bedtime, fine motor, Diwali…" value="${esc(f.q)}" data-input="explore-q" aria-label="Search activities">
        <div class="row">
          <button class="chip" data-act="explore-agefit" aria-pressed="${f.ageFit}">Fits ${esc(D().profile.child.nickname)}'s age</button>
          <select id="explore-dur" data-change="explore-dur" style="width:auto;min-height:40px" aria-label="Maximum duration">
            <option value="">Any length</option>${[5, 10, 15, 20].map((m) => `<option value="${m}" ${String(f.dur) === String(m) ? "selected" : ""}>Up to ${m} min</option>`).join("")}
          </select>
          ${f.cat ? `<button class="chip" aria-pressed="true" data-act="explore-cat" data-cat="">${esc(cat(f.cat).short)} ✕</button>` : ""}
        </div>
      </div>
      ${!f.q && !f.cat ? `<section class="stack"><h3>Areas of development</h3><div class="cat-grid">${LS.CATEGORIES.map((c) => `<button class="cat-tile bg-${c.color}" data-act="explore-cat" data-cat="${c.id}"><b>${esc(c.name)}</b><span>${counts[c.id]} activities</span></button>`).join("")}</div></section>` : ""}
      ${f.cat ? `<p class="muted">${esc(cat(f.cat).blurb)}</p>` : ""}
      ${saved.length && !f.q && !f.cat ? `<section class="stack"><h3>Saved</h3><div class="act-list">${saved.map(actCard).join("")}</div></section>` : ""}
      <section class="stack"><h3>${f.q || f.cat ? `${list.length} ${list.length === 1 ? "activity" : "activities"}` : "All activities"}</h3>
        ${list.length ? `<div class="act-list">${list.map(actCard).join("")}</div>` : `<div class="empty">${icon("compass")}<p>No activities match. Try fewer words or turn off the age filter.</p></div>`}
      </section>`;
  }

  // ---------- Coach ----------
  function coach() {
    const s = S(), c = D().coach, conv = c.conversations.find((x) => x.id === c.currentId);
    const msgs = conv ? conv.messages : [];
    const aiOn = !!s.ai.sample;
    return `
      <section class="stack" style="gap:6px"><h1>Child Coach</h1>
        <p class="muted">Ask about tantrums, sleep, screens, eating, school worries or anything on your mind.</p></section>
      ${notice("info", "", "General parenting guidance, not medical or psychological advice. For health or development concerns, talk to your paediatrician. In an emergency call 112.", "shield")}
      ${!aiOn ? notice("warn", s.ai.reason || "Coach answers come from our curated guides here", "Live AI answers need you to open this app on claude.ai and allow it to use Claude. Curated guidance still works.") : ""}
      ${!msgs.length ? `<section class="stack"><h3>Common questions</h3><div class="chips">${LS.COACH_SCENARIOS.map((x, i) => `<button class="chip" data-act="coach-scenario" data-i="${i}">${esc(x.label)}</button>`).join("")}</div></section>` : ""}
      <section class="chat" id="chat" aria-live="polite">
        ${msgs.map(msgHtml).join("")}
        ${s.ui.coachBusy ? `<div class="msg assistant" id="stream-bubble">${s.ui.streamText ? U.mdLite(s.ui.streamText) : `<span class="thinking" aria-label="Thinking"><i></i><i></i><i></i></span>`}</div>` : ""}
      </section>
      <form class="composer" data-form="coach">
        <textarea id="coach-input" name="q" rows="2" maxlength="2000" placeholder="Describe what's happening…" aria-label="Your question" ${s.ui.coachBusy ? "disabled" : ""}></textarea>
        ${s.ui.coachBusy ? `<button type="button" class="icon-btn" data-act="coach-stop" aria-label="Stop">${icon("stop")}</button>` : `<button class="icon-btn" type="submit" aria-label="Send" style="background:var(--primary);color:var(--primary-ink);border:0">${icon("send")}</button>`}
      </form>
      <div class="row">${msgs.length && !s.ui.coachBusy ? `<button class="btn small" data-act="coach-new">${icon("plus")}New conversation</button>` : ""}</div>
      ${c.conversations.filter((x) => x.id !== c.currentId).length ? `<details class="card" id="d-coach-past"><summary>Past conversations ${icon("more")}</summary><div class="stack">
        ${c.conversations.filter((x) => x.id !== c.currentId).slice().reverse().map((x) => `<div class="row spread"><button class="btn ghost small" data-act="coach-open" data-id="${esc(x.id)}" style="text-align:left">${esc(x.title)}</button><button class="icon-btn" data-act="coach-delete" data-id="${esc(x.id)}" aria-label="Delete conversation">${icon("trash")}</button></div>`).join("")}
      </div></details>` : ""}
      <details class="card" id="d-coach-memory"><summary>What the coach knows ${icon("more")}</summary>
        <div class="stack">
          <label class="check"><input type="checkbox" id="coach-share" data-change="coach-share" ${c.shareProfile ? "checked" : ""}><span>Use my child's profile to personalise answers (nickname, interests, school stage, challenges). When off, only age is shared.</span></label>
          <p class="muted small">Always shared: ${esc(E.ageLabel(LS.app.months()))}, preferred language. Conversations are sent to Claude to generate answers.</p>
          ${c.memory.length ? `<ul class="plain">${c.memory.map((m) => `<li class="row spread"><span>${esc(m.text)}</span><button class="btn ghost small" data-act="mem-del" data-id="${esc(m.id)}">Remove</button></li>`).join("")}</ul>` : `<p class="muted small">Nothing remembered yet. Add facts you'd like the coach to keep in mind.</p>`}
          <form class="row" data-form="mem-add" style="flex-wrap:nowrap"><input type="text" id="mem-text" name="text" maxlength="200" placeholder="e.g. Has a baby sister since June"><button class="btn small" type="submit">Add</button></form>
        </div></details>`;
  }

  function msgHtml(m) {
    if (m.role === "user") {
      return `<div class="msg user">${esc(m.content)}</div>${m.triage ? notice(m.triage.level === "professional" ? "warn" : "danger", m.triage.title, m.triage.text) : ""}`;
    }
    return `<div class="msg assistant">${U.mdLite(m.content)}${m.source === "library" ? `<div class="meta">From the curated guide${m.reason ? " · " + esc(m.reason) : ""}</div>` : m.partial ? `<div class="meta">Stopped before the answer finished.</div>` : ""}</div>`;
  }

  // ---------- School ----------
  function school() {
    const s = S(), list = D().school.assignments, tk = U.todayKey();
    if (s.ui.schoolOpen) return schoolDetail(list.find((x) => x.id === s.ui.schoolOpen));
    const open = list.filter((x) => !x.done).sort((a, b) => (a.dueDate || "9999").localeCompare(b.dueDate || "9999"));
    const done = list.filter((x) => x.done);
    return `
      <section class="stack" style="gap:6px"><h1>School Companion</h1><p class="muted">Turn school notes into a plan your child can lead, with the right amount of help from you.</p></section>
      ${s.ui.schoolNew ? schoolForm() : `<button class="btn primary" data-act="school-new">${icon("plus")}Add a school activity</button>`}
      <section class="stack"><h3>Coming up</h3>
        ${open.length ? open.map((x) => assignmentRow(x, tk)).join("") : `<div class="empty">${icon("school")}<p>Nothing due. When school sends a project, worksheet or theme day, add it here.</p></div>`}
      </section>
      ${done.length ? `<details class="card" id="d-school-done"><summary>Finished (${done.length}) ${icon("more")}</summary><div class="stack">${done.map((x) => assignmentRow(x, tk)).join("")}</div></details>` : ""}
      <section class="card"><h3>Optional practice sheets</h3><p class="muted small">Simple printable pages. Short and playful works best; stop while it's still fun.</p>
        ${(() => {
          const c = D().profile.child, auto = E.practiceLevelFor(LS.app.months()), cur = s.ui.sheetLevel || auto;
          const ints = (c.interests || []).filter((x) => ["animals", "vehicles", "nature", "cooking", "music", "sports", "stories", "pretend", "art", "science", "building"].includes(x));
          return `<p class="small">Made for ${esc(c.nickname)}: ${esc(E.ageLabel(LS.app.months()))}.${ints.length ? ` Pictures follow what ${esc(c.nickname)} likes: ${esc(ints.join(", "))}.` : " Add interests in Profile to get themed pictures."}</p>
          <div class="stack" style="gap:6px"><span class="eyebrow">Level</span><div class="chips">${E.PRACTICE_LEVELS.map((l) => `<button class="chip" data-act="sheet-level" data-level="${l.id}" aria-pressed="${cur === l.id}">${esc(l.name)}${l.id === auto ? " (for age)" : ""}</button>`).join("")}</div>
          <p class="muted small">${esc(E.PRACTICE_LEVELS[cur - 1].hint)}</p></div>`;
        })()}
        <div class="row">${[["count", "Count and write"], ["trace", "Trace lines"], ["pattern", "What comes next?"], ["colour", "Colouring"]].map(([k, l]) => `<button class="btn small" data-act="sheet-gen" data-kind="${k}">${esc(l)}</button>`).join("")}</div>
        ${s.ui.practice ? `<div class="stack">${s.ui.practice.pngUrl
          ? `<img class="sheet-preview" src="${esc(s.ui.practice.pngUrl)}" alt="Practice sheet picture"><p class="muted small">Press and hold the picture to save it to your phone, or right-click and choose “Save image” on a computer.</p>`
          : `<div class="sheet-preview">${s.ui.practice.svg}</div>`}<div class="row"><button class="btn small" data-act="sheet-download">${icon("download")}Save as picture</button><button class="btn ghost small" data-act="sheet-new">Make a new one</button></div></div>` : ""}
      </section>`;
  }

  function assignmentRow(x, tk) {
    const days = x.dueDate ? U.daysBetween(tk, x.dueDate) : null;
    const due = days == null ? "No due date" : days < 0 ? `Was due ${U.formatDate(x.dueDate)}` : days === 0 ? "Due today" : days === 1 ? "Due tomorrow" : `Due in ${days} days`;
    const n = x.checklist.filter((c) => c.done).length;
    return `<button class="act-card" data-act="school-open" data-id="${esc(x.id)}"><div class="row spread"><span class="pill ${x.done ? "mint" : days != null && days <= 2 && days >= 0 ? "peach" : "blue"}">${x.done ? "Done" : esc(due)}</span><span class="muted small">${n}/${x.checklist.length} ready</span></div><h3>${esc(x.title)}</h3><p>${esc(x.subject || (E.ASSIGNMENT_TYPES.find((t) => t.id === x.type) || {}).label || "")}</p></button>`;
  }

  function schoolForm() {
    const s = S(), d = s.ui.schoolDraft || {};
    return `<form class="card" data-form="school-add">
      <h3>New school activity</h3>
      <label class="field">What is it?<input type="text" id="sa-title" name="title" maxlength="120" value="${esc(d.title || "")}" placeholder="e.g. Draw my family, Fruit day, Leaf collage"></label>
      <div class="grid-2">
        <label class="field">Type<select id="sa-type" name="type"><option value="">${s.ai.sample ? "Not sure (work it out from the note)" : "Choose a type"}</option>${E.ASSIGNMENT_TYPES.map((t) => `<option value="${t.id}" ${d.type === t.id ? "selected" : ""}>${esc(t.label)}</option>`).join("")}</select></label>
        <label class="field">Due date<input type="date" id="sa-due" name="dueDate" value="${esc(d.dueDate || "")}"></label>
      </div>
      <label class="field">Subject <span class="hint">Optional</span><input type="text" id="sa-subject" name="subject" maxlength="60" value="${esc(d.subject || "")}"></label>
      <label class="field">The school's note<span class="hint">Paste or type the instructions. They're only used to plan this activity.</span><textarea id="sa-note" name="note" maxlength="6000">${esc(d.note || "")}</textarea></label>
      ${s.ai.sample && s.ai.images ? `<label class="field">Photo of the note or worksheet <span class="hint">Optional. Used once to read the instructions and not stored.</span><input type="file" id="sa-photo" name="photo" accept="${esc(s.ai.images.join(","))}"></label>` : ""}
      ${s.ui.schoolBusy ? `<p class="muted"><span class="thinking"><i></i><i></i><i></i></span> Reading the note and building a plan…</p>` : ""}
      ${s.ui.schoolError ? notice("warn", "", s.ui.schoolError) : ""}
      <div class="row">
        ${s.ai.sample ? `<button class="btn primary" type="submit" name="mode" value="ai" ${s.ui.schoolBusy ? "disabled" : ""}>${icon("spark")}Read it and make a plan</button>` : ""}
        <button class="btn ${s.ai.sample ? "" : "primary"}" type="submit" name="mode" value="template" ${s.ui.schoolBusy ? "disabled" : ""}>Create a plan${s.ai.sample ? " without AI" : ""}</button>
        <button class="btn ghost" type="button" data-act="school-cancel">Cancel</button>
      </div></form>`;
  }

  function schoolDetail(x) {
    if (!x) return `<div class="empty"><p>That assignment was deleted.</p><button class="btn" data-act="school-back">Back</button></div>`;
    const list = (title, items, kind) => items && items.length ? `<div class="stack"><h3>${esc(title)}</h3><ul class="plain">${items.map((i) => `<li>${esc(i)}</li>`).join("")}</ul></div>` : "";
    return `
      <button class="btn ghost small" data-act="school-back" style="align-self:flex-start">${icon("arrowL")}All school activities</button>
      <section class="card hero">
        <div class="row spread"><span class="eyebrow">${esc((E.ASSIGNMENT_TYPES.find((t) => t.id === x.type) || {}).label || "")}</span>${x.dueDate ? `<span class="pill peach">Due ${esc(U.formatDate(x.dueDate))}</span>` : ""}</div>
        <h2>${esc(x.title)}</h2>
        ${x.source === "ai" ? `<p class="muted small">Plan drafted by Claude from the school's note. Check it against the original.</p>` : ""}
        <div class="stack"><h3>1. What the school expects</h3><p>${esc(x.schoolExpects || "See the school's note.")}</p>${x.note ? `<details id="d-note-${esc(x.id)}"><summary class="muted small" style="cursor:pointer">Original note</summary><p class="small" style="white-space:pre-wrap">${esc(x.note)}</p></details>` : ""}</div>
        ${list("2. What you need to prepare", [...(x.parentPrep || []), ...(x.materials || []).map((m) => "Material: " + m)])}
        ${list(`3. What ${D().profile.child.nickname} can do on their own`, x.childCan)}
        ${list("4. Where your help fits", x.parentHelp)}
        <div class="stack"><h3>5. Explain it to your child</h3><div class="say"><q>${esc(x.childExplanation)}</q></div></div>
        ${list("Steps", x.steps)}
        ${list("Ideas", x.ideas)}
        ${notice("calm", "", "Let your child lead and make choices, even if the result looks less polished. Teachers want to see the child's own work.", "heart")}
      </section>
      <section class="card"><h3>6. Checklist</h3>
        <div>${x.checklist.map((c, i) => `<label class="check ${c.done ? "done" : ""}"><input type="checkbox" id="chk-${esc(x.id)}-${i}" data-change="check-toggle" data-id="${esc(x.id)}" data-i="${i}" ${c.done ? "checked" : ""}><span>${esc(c.text)}</span></label>`).join("")}</div>
        <form class="row" data-form="check-add" data-id="${esc(x.id)}" style="flex-wrap:nowrap"><input type="text" id="chk-new" name="text" maxlength="140" placeholder="Add a step"><button class="btn small" type="submit">Add</button></form>
      </section>
      <div class="row">
        <button class="btn ${x.done ? "" : "primary"}" data-act="school-done" data-id="${esc(x.id)}">${icon("check")}${x.done ? "Mark as not done" : "Mark as finished"}</button>
        <button class="btn danger" data-act="school-delete" data-id="${esc(x.id)}">${icon("trash")}Delete</button>
      </div>`;
  }

  // ---------- Habits ----------
  function habits() {
    const h = D().habits, tk = U.todayKey(), week = U.weekKeys(tk), s = S();
    const on = h.list.filter((x) => x.on);
    const practicedDays = week.filter((k) => (h.logs[k] || []).length).length;
    const yoga = LS.ACTIVITIES.filter((a) => a.category === "mindfulness");
    return `
      <section class="stack" style="gap:6px"><h1>Habits & Yoga</h1><p class="muted">Small routines, practised together. Missed days are normal. Just pick up again.</p></section>
      <section class="card">
        <div class="row spread"><h3>This week</h3><span class="pill mint">${practicedDays ? `${practicedDays} ${practicedDays === 1 ? "day" : "days"} practised` : "A fresh week"}</span></div>
        ${on.length ? `<div class="habit-grid"><table><thead><tr><th></th>${week.map((k, i) => `<th>${"MTWTFSS"[i]}<br>${Number(k.slice(8))}</th>`).join("")}</tr></thead><tbody>
          ${on.map((x) => `<tr><td class="name">${esc(x.name)}<small>${esc(x.when || "")}</small></td>${week.map((k) => { const done = (h.logs[k] || []).includes(x.id); const future = k > tk; return `<td><button class="hcell" data-act="habit-toggle" data-id="${esc(x.id)}" data-date="${k}" aria-pressed="${done}" ${future ? "disabled" : ""} aria-label="${esc(x.name)} on ${k}${done ? ", done" : ""}">${done ? icon("check") : ""}</button></td>`; }).join("")}</tr>`).join("")}
        </tbody></table></div>` : `<div class="empty"><p>No habits switched on. Choose one or two below.</p></div>`}
      </section>
      <section class="stack"><h3>Routine cards</h3><div class="grid-2">
        ${on.map((x) => `<div class="card soft"><h4>${esc(x.name)}</h4><ol class="steps">${(x.steps || []).map((st) => `<li><span>${esc(st)}</span></li>`).join("")}</ol></div>`).join("")}
      </div></section>
      <details class="card" id="d-habits-manage"><summary>Choose habits ${icon("more")}</summary><div class="stack">
        ${h.list.map((x) => `<div class="row spread"><label class="check" style="flex:1"><input type="checkbox" id="hb-${esc(x.id)}" data-change="habit-onoff" data-id="${esc(x.id)}" ${x.on ? "checked" : ""}><span>${esc(x.name)}</span></label>${x.custom ? `<button class="btn ghost small" data-act="habit-delete" data-id="${esc(x.id)}">Remove</button>` : ""}</div>`).join("")}
        <form class="stack" data-form="habit-add"><label class="field">Add your own<input type="text" id="hb-name" name="name" maxlength="60" placeholder="e.g. Put shoes on the rack"></label><input type="text" id="hb-steps" name="steps" maxlength="200" placeholder="Steps, separated by commas (optional)" aria-label="Steps"><button class="btn small" type="submit" style="align-self:flex-start">Add habit</button></form>
      </div></details>
      <section class="stack"><h3>Yoga and calm activities</h3>${notice("warn", "", "Keep yoga playful and gentle. Never force a pose, hold breath, or continue if anything hurts.", "shield")}<div class="act-list">${yoga.map(actCard).join("")}</div></section>`;
  }

  // ---------- Plans ----------
  function plans() {
    const pl = D().plans, plan = pl.active, tk = U.todayKey();
    if (!plan) {
      return `
        <section class="stack" style="gap:6px"><h1>Learning Plans</h1><p class="muted">Choose one goal. Each day brings one small action. The plan adjusts to how your child responds.</p></section>
        <div class="grid-2">${LS.PLAN_GOALS.map((g) => `<div class="card"><h3>${esc(g.name)}</h3><p class="muted small">${esc(g.categories.map((c) => cat(c).short).join(" · "))}</p><div class="row"><button class="btn primary small" data-act="plan-start" data-goal="${g.id}" data-len="7">7-day plan</button><button class="btn small" data-act="plan-start" data-goal="${g.id}" data-len="30">30 days</button></div></div>`).join("")}</div>
        ${pl.history.length ? planHistory(pl.history) : ""}`;
    }
    const cur = plan.paused ? null : E.currentPlanDay(plan, tk);
    const done = plan.days.filter((d) => d.status === "done").length;
    const finished = !plan.days.some((d) => d.status === "pending");
    const s = S();
    const reviewDay = plan.days.find((d) => d.review && d.status !== "pending" && !plan.reviews[d.day]);
    return `
      <section class="stack" style="gap:6px"><span class="eyebrow">Learning plan</span><h1>${esc(plan.goalName)}</h1></section>
      <section class="card hero"><div class="row" style="gap:16px;flex-wrap:nowrap">${ring(done, plan.length, `${done} of ${plan.length} days done`)}
        <div class="stack" style="gap:4px"><p><strong>${done} of ${plan.length}</strong> days done${plan.days.filter((d) => d.status === "skipped").length ? `, ${plan.days.filter((d) => d.status === "skipped").length} skipped` : ""}.</p>
        <p class="muted small">${plan.paused ? "Paused. Your history is kept." : finished ? "Plan complete. Well done for showing up." : "Skipping a day is fine. The plan waits for you."}</p></div></div>
        <div class="row">${plan.paused ? `<button class="btn primary small" data-act="plan-resume">${icon("play")}Resume from today</button>` : finished ? "" : `<button class="btn small" data-act="plan-pause">${icon("pause")}Pause</button>`}
          <button class="btn small" data-act="plan-restart">${icon("refresh")}Restart</button><button class="btn ghost small" data-act="plan-end">${finished ? "Choose a new goal" : "End plan"}</button></div>
      </section>
      ${reviewDay ? `<form class="card soft" data-form="plan-review" data-day="${reviewDay.day}"><h3>Week ${Math.ceil(reviewDay.day / 7)} review</h3><p class="muted small">What changed this week? What will you keep doing?</p><textarea id="plan-review-text" name="text" maxlength="800"></textarea><button class="btn small" type="submit" style="align-self:flex-start">Save review</button></form>` : ""}
      ${cur ? (() => { const a = A(cur.activityId) || LS.FALLBACK_ACTIVITY, alt = A(cur.altId); return `<section class="card">
        <div class="row spread"><span class="eyebrow">Day ${cur.day}${cur.date > tk ? ` · planned for ${esc(U.formatDate(cur.date))}` : ""}</span><span class="pill">${a.duration} min · ${esc(LS.ui.diffLabel(a.difficulty))}</span></div>
        <h2>${esc(a.title)}</h2>${cur.revisit ? `<p class="muted small">A deliberate repeat: practising again builds the skill.</p>` : ""}${cur.adjusted ? `<p class="muted small">Adjusted (${esc(cur.adjusted)}) based on your last feedback.</p>` : ""}${cur.version ? `<p class="muted small">Based on your last note, try the <strong>${cur.version === "easier" ? "easier" : "challenge"}</strong> version: ${esc(cur.version === "easier" ? a.easier : a.harder)}</p>` : ""}
        <p>${esc(a.objective)}</p><p class="muted small">You'll need: ${esc(a.materials.join(", "))}</p>
        ${s.ui.completing === a.id ? completeForm(a, "plan:" + cur.day) : `<div class="row"><button class="btn primary" data-act="open-activity" data-id="${esc(a.id)}">Open steps</button><button class="btn" data-act="show-complete" data-id="${esc(a.id)}">${icon("check")}Mark done</button><button class="btn ghost" data-act="plan-skip" data-day="${cur.day}">Skip today</button>${alt ? `<button class="btn ghost" data-act="plan-swap" data-day="${cur.day}">Try “${esc(alt.title)}” instead</button>` : ""}</div>`}
      </section>`; })() : ""}
      <section class="card"><h3>All days</h3><div class="plan-days">${plan.days.map((d) => { const a = A(d.activityId) || LS.FALLBACK_ACTIVITY; return `<div class="plan-day ${cur && cur.day === d.day ? "current" : ""}"><span class="n">${d.day}</span><button class="btn ghost small" style="justify-content:flex-start;text-align:left;padding:0;min-height:0" data-act="open-activity" data-id="${esc(a.id)}">${esc(a.title)}</button><span class="pill ${d.status === "done" ? "mint" : d.status === "skipped" ? "" : "blue"}">${d.status === "done" ? (d.fit ? { easy: "Easy", right: "Right", hard: "Hard" }[d.fit] : "Done") : d.status === "skipped" ? "Skipped" : esc(U.formatDate(d.date))}</span></div>`; }).join("")}</div></section>
      ${Object.keys(plan.reviews).length ? `<section class="card"><h3>Your reviews</h3>${Object.entries(plan.reviews).map(([k, v]) => `<p><strong>Week ${Math.ceil(k / 7)}:</strong> ${esc(v)}</p>`).join("")}</section>` : ""}
      ${pl.history.length ? planHistory(pl.history) : ""}`;
  }

  function planHistory(h) {
    return `<details class="card" id="d-plan-history"><summary>Past plans (${h.length}) ${icon("more")}</summary><div class="stack">${h.slice().reverse().map((p) => `<p>${esc(p.goalName)} · ${p.days.filter((d) => d.status === "done").length}/${p.length} days · started ${esc(U.formatDate(p.start))}</p>`).join("")}</div></details>`;
  }

  // ---------- Growth ----------
  function growth() {
    const j = D().journal, sum = E.summarizeProgress(LS.ACTIVITIES, j, D().habits, D().plans.active);
    const max = Math.max(1, ...Object.values(sum.byCategory));
    const tk = U.todayKey(), s = S();
    const monthStart = tk.slice(0, 8) + "01";
    const first = (U.parseKey(monthStart).getDay() + 6) % 7;
    const daysInMonth = new Date(Number(tk.slice(0, 4)), Number(tk.slice(5, 7)), 0).getDate();
    const doneDays = new Set(j.completions.map((c) => c.date));
    const recent = j.completions.slice(-12).reverse();
    return `
      <section class="stack" style="gap:6px"><h1>Growth Journey</h1><p class="muted">A record of what you've explored together.</p></section>
      ${notice("info", "", "These numbers show what you've tried in the app. They aren't a measure of your child's development, intelligence or progress compared with anyone else.", "info")}
      <div class="grid-tiles">
        <div class="tile"><b>${sum.total}</b><span>activities done</span></div>
        <div class="tile"><b>${sum.thisWeek}</b><span>this week</span></div>
        <div class="tile"><b>${sum.explored}/9</b><span>areas explored</span></div>
        <div class="tile"><b>${sum.habitDaysThisWeek}</b><span>habit days this week</span></div>
      </div>
      <section class="card"><h3>Areas you've explored</h3><div class="bars">${LS.CATEGORIES.map((c) => `<div class="bar"><span>${esc(c.short)}</span><span class="track"><span class="fill" style="width:${(sum.byCategory[c.id] / max) * 100}%"></span></span><b>${sum.byCategory[c.id]}</b></div>`).join("")}</div></section>
      ${sum.favorites.length ? `<section class="card"><h3>What ${esc(D().profile.child.nickname)} loved</h3><div class="chips">${sum.favorites.map((t) => `<span class="pill peach">${esc(t.replace(/-/g, " "))}</span>`).join("")}</div></section>` : ""}
      <section class="card"><h3>Suggested next steps</h3><ul class="plain">${sum.nextSteps.map((n) => `<li>${esc(n.text)} ${n.kind === "category" ? `<button class="btn ghost small" data-act="explore-cat" data-cat="${n.category}">Explore</button>` : n.kind === "plan" ? `<button class="btn ghost small" data-act="nav" data-route="plans">Plans</button>` : `<button class="btn ghost small" data-act="nav" data-route="habits">Habits</button>`}</li>`).join("")}
        ${(D().profile.goals || []).length ? `<li>Goals you're working on: ${esc(D().profile.goals.map((g) => (LS.PLAN_GOALS.find((x) => x.id === g) || {}).name).filter(Boolean).join(", "))}</li>` : ""}</ul></section>
      <section class="card"><div class="section-title"><h3>${esc(U.parseKey(tk).toLocaleDateString(undefined, { month: "long", year: "numeric" }))}</h3><span class="muted small">Days you played together</span></div>
        <div class="cal">${["M", "T", "W", "T", "F", "S", "S"].map((d) => `<span class="h">${d}</span>`).join("")}${Array.from({ length: first }, () => `<span class="c blank"></span>`).join("")}${Array.from({ length: daysInMonth }, (_, i) => { const k = tk.slice(0, 8) + String(i + 1).padStart(2, "0"); return `<span class="c ${doneDays.has(k) ? "done" : ""} ${k === tk ? "today" : ""}">${i + 1}</span>`; }).join("")}</div></section>
      <section class="card"><h3>Recent activities</h3>${recent.length ? `<div class="stack">${recent.map((c) => { const a = A(c.activityId); return `<div class="stack" style="gap:2px"><div class="row spread"><button class="btn ghost small" style="padding:0;min-height:0" data-act="open-activity" data-id="${esc(c.activityId)}">${esc(a ? a.title : "Activity")}</button><span class="muted small">${esc(U.formatDate(c.date))}${c.engagement ? " · " + esc({ loved: "Loved it", ok: "Okay", "not-today": "Not today" }[c.engagement] || "") : ""}</span></div>${c.reflection ? `<p class="muted small">“${esc(c.reflection)}”</p>` : ""}</div>`; }).join("")}</div>` : `<div class="empty"><p>When you mark an activity done, it appears here with your notes.</p></div>`}</section>
      <section class="card"><h3>Weekly reflection</h3>
        <form class="stack" data-form="weekly-add"><textarea id="weekly-text" name="text" maxlength="800" placeholder="What went well this week? What surprised you?"></textarea><button class="btn small" type="submit" style="align-self:flex-start">Save reflection</button></form>
        ${j.weekly.slice().reverse().slice(0, 6).map((w) => `<div class="row spread"><p><strong>Week of ${esc(U.formatDate(w.week))}:</strong> ${esc(w.text)}</p><button class="btn ghost small" data-act="weekly-del" data-week="${esc(w.week)}">Delete</button></div>`).join("")}
      </section>
      <section class="card"><h3>Private notes</h3><p class="muted small">Only you can see these.</p>
        <form class="stack" data-form="note-add"><textarea id="note-text" name="text" maxlength="1000" placeholder="Observations, funny moments, things to remember…"></textarea><button class="btn small" type="submit" style="align-self:flex-start">Add note</button></form>
        ${j.notes.slice().reverse().map((n) => `<div class="row spread" style="align-items:flex-start;flex-wrap:nowrap"><p style="min-width:0"><span class="muted small">${esc(U.formatDate(n.date))}</span><br>${esc(n.text)}</p><button class="btn ghost small" data-act="note-del" data-id="${esc(n.id)}">Delete</button></div>`).join("")}
      </section>`;
  }

  // ---------- Resources ----------
  // ---------- Feedback ----------
  function stars(group, value, size) {
    return `<div class="stars ${size || ""}" role="group" aria-label="${esc(group === "overall" ? "Overall rating" : "Rating")}">${[1, 2, 3, 4, 5].map((n) => `<button type="button" class="starbtn" data-act="fb-star" data-part="${esc(group)}" data-value="${n}" aria-pressed="${n <= (value || 0)}" aria-label="${n} star${n > 1 ? "s" : ""}">${icon("star")}</button>`).join("")}</div>`;
  }
  const starText = (n) => `<span class="star-text" aria-label="${n} out of 5">${"★".repeat(n)}<span>${"★".repeat(5 - n)}</span></span>`;

  function feedback() {
    const fb = S().ui.fb;
    if (!fb.loaded) return `<section class="stack"><h1>Feedback</h1><p class="muted"><span class="thinking"><i></i><i></i><i></i></span></p></section>`;
    const d = fb.draft, E2 = E.FEEDBACK_PARTS;
    let body;
    if (fb.mine && !fb.editing) {
      const m = E.sanitizeFeedback(fb.mine);
      body = `<section class="card hero"><h2>Thank you!</h2>
        <p class="muted">${fb.savedTo === "browser" ? "Your feedback is saved in this browser." : "Your feedback has been sent to the person who shared this app."}${m.at ? ` Sent ${esc(U.formatDate(m.at.slice(0, 10)))}.` : ""}</p>
        <div class="row"><span class="eyebrow">Overall</span>${starText(m.overall || 0)}</div>
        ${Object.keys(m.parts).length ? `<ul class="plain">${E2.filter((p) => m.parts[p.id]).map((p) => `<li class="row spread"><span>${esc(p.name)}</span>${starText(m.parts[p.id])}</li>`).join("")}</ul>` : ""}
        ${m.comment ? `<div class="why"><p style="white-space:pre-wrap">${esc(m.comment)}</p></div>` : ""}
        ${fb.savedTo === "browser" ? `${notice("warn", "Your access can't send feedback directly", "Copy it and send it to the person who shared LittleSteps with you, for example on WhatsApp.")}
          <textarea id="fb-text" readonly style="min-height:120px">${esc(E.feedbackText(m))}</textarea>
          <button class="btn primary" data-act="copy" data-text-from="fb-text" style="align-self:flex-start">${icon("copy")}Copy feedback</button>` : ""}
        <button class="btn" data-act="fb-edit" style="align-self:flex-start">Change my feedback</button>
      </section>`;
    } else {
      body = `<form class="stack" data-form="fb-submit">
        <section class="card"><h3>How would you rate ${esc(LS.config.productName)} overall?</h3>${stars("overall", d.overall, "big")}
          <p class="muted small">${["Tap a star", "Not helpful", "Slightly helpful", "Helpful", "Very helpful", "Love it"][d.overall || 0]}</p></section>
        <section class="card"><h3>Which parts did you like?</h3><p class="muted small">Rate the parts you've tried. Leave the stars empty for anything you haven't used.</p>
          <div class="fb-parts">${E2.map((p) => `<div class="fb-part"><div class="fb-label"><span class="fb-name">${esc(p.name)}</span>${d.parts[p.id] ? `<button type="button" class="linklike" data-act="fb-notused" data-part="${p.id}">Clear (haven't used)</button>` : `<span class="muted">Not rated</span>`}</div>${stars(p.id, d.parts[p.id])}</div>`).join("")}</div></section>
        <section class="card"><label class="field">Anything you'd like to tell us?<span class="hint">What helped? What was confusing? What should we add?</span><textarea id="fb-comment" name="comment" maxlength="1000" data-input="fb-comment">${esc(d.comment || "")}</textarea></label></section>
        ${fb.error ? notice("warn", "", fb.error) : ""}
        <p class="muted small">The person who shared this app will see your feedback with your name. It doesn't include your child's details or your notes.</p>
        <div class="row"><button class="btn primary" type="submit" ${fb.busy ? "disabled" : ""}>${icon("send")}${fb.mine ? "Update feedback" : "Send feedback"}</button>${fb.mine ? `<button type="button" class="btn ghost" data-act="fb-cancel">Cancel</button>` : ""}</div>
      </form>`;
    }
    return `<section class="stack" style="gap:6px"><h1>Feedback</h1><p class="muted">Tell us what's helping your family and what isn't. It takes about a minute.</p></section>${body}${fb.owner ? feedbackSummary(fb) : ""}`;
  }

  // Only the app's owner sees this: everyone's feedback, without names.
  function feedbackSummary(fb) {
    const head = `<div class="row spread"><h2>Feedback from parents</h2><div class="row">${fb.all && fb.all.length ? `<button class="btn small" data-act="fb-csv">${icon("download")}Download spreadsheet</button>` : ""}<button class="btn small" data-act="fb-refresh">${icon("refresh")}Refresh</button></div></div><p class="muted small">Only you can see this section and download the spreadsheet, because you own the app.</p>
      ${fb.csvText ? `<label class="field">Spreadsheet (CSV): copy this into a file or a Google Sheet<textarea id="fb-csv-text" readonly style="min-height:120px;font-family:ui-monospace,monospace;font-size:.8rem">${esc(fb.csvText)}</textarea></label><button class="btn small" data-act="copy" data-text-from="fb-csv-text" style="align-self:flex-start">${icon("copy")}Copy</button>` : ""}`;
    if (fb.allError) return `<section class="card">${head}${notice("warn", "", fb.allError)}</section>`;
    if (!fb.all) return `<section class="card">${head}<p class="muted"><span class="thinking"><i></i><i></i><i></i></span></p></section>`;
    const sum = E.summarizeFeedback(fb.all);
    if (!sum.count) return `<section class="card">${head}<div class="empty">${icon("star")}<p>No feedback yet. It appears here as parents send it.</p></div></section>`;
    const maxDist = Math.max(1, ...sum.dist.map((x) => x.count));
    return `<section class="card">${head}
      <div class="grid-tiles"><div class="tile"><b>${sum.overall.toFixed(1)}</b><span>average out of 5</span></div><div class="tile"><b>${sum.count}</b><span>${sum.count === 1 ? "parent" : "parents"} responded</span></div></div>
      <h3>Overall ratings</h3><div class="bars">${sum.dist.map((x) => `<div class="bar"><span>${"★".repeat(x.stars)}</span><span class="track"><span class="fill" style="width:${(x.count / maxDist) * 100}%"></span></span><b>${x.count}</b></div>`).join("")}</div>
      <h3>By part of the app</h3><div class="bars">${sum.parts.map((p) => `<div class="bar"><span>${esc(p.name)}</span><span class="track"><span class="fill" style="width:${((p.avg || 0) / 5) * 100}%"></span></span><b title="${p.count} ratings">${p.avg == null ? "–" : p.avg.toFixed(1)}</b></div>`).join("")}</div>
      <p class="muted small">Average out of 5. Parts nobody has rated show “–”.</p>
      <h3>Responses</h3><div class="stack">${sum.responses.map((r) => { const who = (r.from && fb.people && fb.people[r.from]) || {}; const rated = E.FEEDBACK_PARTS.filter((p) => r.parts[p.id]); return `<div class="why stack" style="gap:4px">
        <div class="row spread"><span><strong>${esc(who.name || "Name not shared")}</strong>${who.email ? ` <span class="muted small">${esc(who.email)}</span>` : ""}</span><span class="muted small">${esc(U.formatDate(r.at.slice(0, 10)))}</span></div>
        <div class="row">${starText(r.overall)}</div>
        ${rated.length ? `<p class="muted small">${rated.map((p) => `${esc(p.name)} ${r.parts[p.id]}/5`).join(" · ")}</p>` : ""}
        ${r.comment ? `<p style="white-space:pre-wrap">${esc(r.comment)}</p>` : ""}</div>`; }).join("")}</div>
    </section>`;
  }

  function resources() {
    return `
      <section class="stack" style="gap:6px"><h1>Parent Resources</h1><p class="muted">Short, practical guides. General information, not medical advice.</p></section>
      <section class="card"><h3>Helplines (India)</h3>
        ${LS.config.emergency.map((e) => `<div class="copyline"><span>${esc(e.label)}</span><span class="row"><b>${esc(e.number)}</b><button class="btn ghost small" data-act="copy" data-text="${esc(e.number)}" aria-label="Copy ${esc(e.number)}">${icon("copy")}</button></span></div>`).join("")}
        <p class="muted small">Outside India, use your local emergency number.</p></section>
      ${LS.RESOURCES.map((r) => `<details class="card" id="d-res-${esc(r.id)}"><summary>${esc(r.title)} ${icon("more")}</summary><ul class="plain">${r.body.map((b) => `<li>${esc(b)}</li>`).join("")}</ul></details>`).join("")}`;
  }

  // ---------- Profile ----------
  function profile() {
    const p = D().profile, c = p.child, cfg = LS.config, s = S();
    const r = (p.settings && p.settings.reminders) || {};
    const months = LS.app.months();
    const report = E.validateContent(LS.ACTIVITIES);
    const review = LS.ACTIVITIES.reduce((m, a) => ((m[a.review.status] = (m[a.review.status] || 0) + 1), m), {});
    const modeText = { cloud: "Saved privately to your claude.ai account in this app. People you share the app with have their own separate space and can't see yours.", local: "Saved in this browser only. Open the app on claude.ai while signed in to save to your account.", memory: "Not being saved. This browser is blocking storage." }[LS.store.mode];
    return `
      <section class="stack" style="gap:6px"><h1>Profile & Settings</h1></section>
      <form class="card" data-form="profile-save">
        <h3>Child profile</h3>
        <label class="field">Nickname<input type="text" id="pf-nick" name="nickname" required maxlength="40" value="${esc(c.nickname)}"></label>
        ${c.dob ? `<label class="field">Date of birth<input type="date" id="pf-dob" name="dob" max="${U.todayKey()}" value="${esc(c.dob)}"></label>` : `<label class="field">Age in months <span class="hint">Currently ${esc(E.ageLabel(months))}</span><input type="number" id="pf-months" name="ageMonths" min="12" max="108" value="${months}"></label>`}
        <label class="field">Your name <span class="hint">Optional</span><input type="text" id="pf-parent" name="parentName" maxlength="40" value="${esc(p.parentName || "")}"></label>
        <div class="stack"><span class="eyebrow">Interests</span><div class="chips">${cfg.interests.map((i) => `<button type="button" class="chip" data-act="toggle-chip" data-group="pf-interests" data-value="${i}" aria-pressed="${(s.ui.pfInterests || c.interests || []).includes(i)}">${esc(i[0].toUpperCase() + i.slice(1))}</button>`).join("")}</div></div>
        <div class="stack"><span class="eyebrow">Goals</span><div class="chips">${LS.PLAN_GOALS.map((g) => `<button type="button" class="chip" data-act="toggle-chip" data-group="pf-goals" data-value="${g.id}" aria-pressed="${(s.ui.pfGoals || p.goals || []).includes(g.id)}">${esc(g.name)}</button>`).join("")}</div></div>
        <div class="grid-2">
          <label class="field">Daily time<select id="pf-dur" name="duration">${cfg.durations.map((m) => `<option value="${m}" ${c.duration === m ? "selected" : ""}>${m} minutes</option>`).join("")}</select></label>
          <label class="field">School stage<select id="pf-stage" name="schoolStage">${cfg.schoolStages.map((x) => `<option ${c.schoolStage === x ? "selected" : ""}>${esc(x)}</option>`).join("")}</select></label>
          <label class="field">Language<select id="pf-lang" name="language">${cfg.languages.map((x) => `<option ${c.language === x ? "selected" : ""}>${esc(x)}</option>`).join("")}</select></label>
        </div>
        <label class="field">Routines and challenges<textarea id="pf-ch" name="challenges" maxlength="500">${esc(c.challenges || "")}</textarea></label>
        <label class="field">Adaptations<textarea id="pf-ad" name="adaptations" maxlength="500">${esc(c.adaptations || "")}</textarea></label>
        <h3>Reminders</h3>
        <p class="muted small">Reminders appear gently on the Today screen when you open the app. This app can't send phone notifications.</p>
        ${[["school", "Upcoming school activities", r.school !== false], ["weekly", "Sunday weekly reflection", r.weekly !== false], ["habits", "Evening habit check-in", !!r.habits]].map(([k, l, v]) => `<label class="check"><input type="checkbox" id="rm-${k}" name="rm-${k}" ${v ? "checked" : ""}><span>${esc(l)}</span></label>`).join("")}
        <button class="btn primary" type="submit" style="align-self:flex-start">Save changes</button>
      </form>
      <section class="card"><h3>Privacy and your data</h3>
        ${notice(LS.store.mode === "cloud" ? "calm" : "warn", "Where your data lives", modeText, "lock")}
        <ul class="plain small">
          <li>We store only what you enter: nickname, age, interests, goals, notes and activity history. No photos, recordings or school names are required.</li>
          <li>Coach questions and school notes are sent to Claude to generate answers, using your own Claude account. The coach uses your child's profile only if you allow it.</li>
          <li>School photos are read once and never stored.</li>
          <li>There are no ads, no public profiles and no comparisons with other children.</li>
        </ul>
        <div class="row">
          <button class="btn" data-act="export-data">${icon("download")}Export my data</button>
          <button class="btn danger" data-act="delete-ask">${icon("trash")}Delete everything</button>
        </div>
        ${s.ui.exportText ? `<label class="field">Your data (copy and keep it somewhere safe)<textarea id="export-text" readonly style="min-height:160px;font-family:ui-monospace,monospace;font-size:.8rem">${esc(s.ui.exportText)}</textarea></label><button class="btn small" data-act="copy" data-text-from="export-text" style="align-self:flex-start">${icon("copy")}Copy</button>` : ""}
      </section>
      <details class="card" id="d-about-library"><summary>About the activity library ${icon("more")}</summary><div class="stack small">
        <p>${LS.ACTIVITIES.length} activities across ${LS.CATEGORIES.length} areas. Each one passes automatic checks for complete instructions, age range, duplicate titles, unsafe wording and missing safety notes${report.length ? ` (${report.length} currently need attention)` : " (all passing)"}.</p>
        <p>Review status: ${Object.entries(review).map(([k, v]) => `${esc(k.replace(/-/g, " "))}: ${v}`).join(", ")}. Activities are drafted from widely used early-childhood practice and are waiting for sign-off by a qualified early-childhood professional.</p>
        <p>Daily tips come from this curated library. AI is used for coaching and reading school notes, never to invent daily activities without review.</p>
      </div></details>
      <p class="muted small">${esc(cfg.productName)} offers general parenting ideas and isn't a substitute for advice from your paediatrician or a qualified specialist.</p>`;
  }

  function loading() {
    return `<div class="loading"><div class="stack" style="align-items:center">${brandMark()}<p>Opening your family space…</p></div></div>`;
  }

  LS.views = { layout, onboarding, today, explore, coach, school, habits, plans, growth, resources, profile, feedback, loading, msgHtml, NAV };
})();
