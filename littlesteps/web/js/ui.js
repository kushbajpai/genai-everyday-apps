// Shared UI helpers: icons and reusable HTML components. Every value from data or the user
// passes through esc() before it reaches innerHTML.
(function () {
  const LS = (globalThis.LS = globalThis.LS || {});
  const esc = LS.util.escapeHtml;

  const P = {
    sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    compass: '<circle cx="12" cy="12" r="9"/><path d="m15.5 8.5-2 5-5 2 2-5z"/>',
    chat: '<path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/>',
    school: '<path d="M3 9l9-5 9 5-9 5z"/><path d="M7 11.5V16c0 1.4 2.2 3 5 3s5-1.6 5-3v-4.5"/>',
    more: '<circle cx="5" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="19" cy="12" r="1.6"/>',
    leaf: '<path d="M5 19c0-8 5-13 15-14-1 10-6 15-14 15"/><path d="M5 19 13 11"/>',
    route: '<circle cx="6" cy="18" r="2.5"/><circle cx="18" cy="6" r="2.5"/><path d="M8.5 18H15a3 3 0 0 0 0-6H9a3 3 0 0 1 0-6h6.5"/>',
    sprout: '<path d="M12 21v-8"/><path d="M12 13c0-4-3-6-7-6 0 4 3 6 7 6zM12 11c0-4 3-7 7-7 0 4-3 7-7 7z"/>',
    book: '<path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z"/><path d="M4 19V5"/>',
    star: '<path d="m12 3 2.8 5.7 6.2.9-4.5 4.4 1 6.2L12 17.3 6.5 20.2l1-6.2L3 9.6l6.2-.9z"/>',
    user: '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
    clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    box: '<path d="M3 7l9-4 9 4-9 4z"/><path d="M3 7v10l9 4 9-4V7"/>',
    spark: '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M6 18l2.5-2.5M15.5 8.5 18 6"/>',
    check: '<path d="m5 12 5 5 9-10"/>',
    x: '<path d="M6 6l12 12M18 6 6 18"/>',
    heart: '<path d="M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10z"/>',
    bookmark: '<path d="M6 3h12v18l-6-4-6 4z"/>',
    refresh: '<path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 4v7h-7"/>',
    play: '<path d="M7 4v16l13-8z"/>',
    shield: '<path d="M12 3 4 6v6c0 5 3.5 8 8 9 4.5-1 8-4 8-9V6z"/>',
    alert: '<path d="M12 3 2 20h20z"/><path d="M12 10v4M12 17v.5"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8v.5"/>',
    plus: '<path d="M12 5v14M5 12h14"/>',
    trash: '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
    send: '<path d="M4 12 20 4l-6 16-3-7z"/>',
    stop: '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    download: '<path d="M12 4v11M7 10l5 5 5-5M5 20h14"/>',
    copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/>',
    calendar: '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/>',
    lock: '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
    upload: '<path d="M12 20V9M7 14l5-5 5 5M5 4h14"/>',
    pause: '<path d="M8 5v14M16 5v14"/>',
    arrowR: '<path d="M5 12h14M13 6l6 6-6 6"/>',
    arrowL: '<path d="M19 12H5M11 6l-6 6 6 6"/>',
    phone: '<path d="M5 4h4l2 5-2.5 1.5a11 11 0 0 0 5 5L15 13l5 2v4a2 2 0 0 1-2 2A16 16 0 0 1 3 6a2 2 0 0 1 2-2"/>',
  };
  const icon = (name) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${P[name] || ""}</svg>`;

  const brandMark = () => `<svg class="brand-mark" viewBox="0 0 40 40" aria-hidden="true"><rect width="40" height="40" rx="12" fill="var(--peach)"/><circle cx="15" cy="25" r="5.5" fill="var(--peach-ink)" opacity=".9"/><circle cx="26" cy="16" r="4" fill="var(--primary)"/><path d="M11 13c2-3 5-4 8-3" stroke="var(--mint-ink)" stroke-width="2.4" fill="none" stroke-linecap="round"/></svg>`;

  const heroArt = () => `<svg class="hero-art" viewBox="0 0 340 170" aria-hidden="true">
    <rect x="0" y="0" width="340" height="170" rx="24" fill="var(--blue)"/>
    <circle cx="282" cy="44" r="20" fill="var(--peach)"/>
    <path d="M0 130 C70 100 120 150 190 125 S300 105 340 120 V170 H0Z" fill="var(--mint)"/>
    <g fill="var(--surface)" stroke="var(--ink-2)" stroke-width="1.5">
      <rect x="62" y="98" width="34" height="14" rx="4"/><rect x="104" y="84" width="34" height="14" rx="4"/><rect x="146" y="70" width="34" height="14" rx="4"/><rect x="188" y="56" width="34" height="14" rx="4"/>
    </g>
    <circle cx="80" cy="82" r="9" fill="var(--peach-ink)"/><path d="M80 91v14M80 96l-7 6M80 96l8 4" stroke="var(--peach-ink)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="205" cy="38" r="7" fill="var(--lavender-ink)"/><path d="M205 45v9M205 49l-5 4M205 49l5 3" stroke="var(--lavender-ink)" stroke-width="2.6" stroke-linecap="round"/>
  </svg>`;

  const cat = (id) => (LS.CATEGORIES || []).find((c) => c.id === id) || { id, name: id, short: id, color: "blue" };
  const catPill = (id) => { const c = cat(id); return `<span class="pill ${c.color}">${esc(c.short)}</span>`; };
  const diffLabel = (d) => ["", "Gentle", "Moderate", "Stretch"][d] || "";

  function notice(kind, title, body, ic) {
    return `<div class="notice ${kind}" role="${kind === "danger" ? "alert" : "status"}">${icon(ic || (kind === "danger" ? "alert" : kind === "warn" ? "alert" : "info"))}<div>${title ? `<strong>${esc(title)}</strong>` : ""}${body ? `<span>${esc(body)}</span>` : ""}</div></div>`;
  }

  function actCard(a) {
    return `<button class="act-card" data-act="open-activity" data-id="${esc(a.id)}">
      <div class="row">${catPill(a.category)}<span class="pill">${a.duration} min</span></div>
      <h3>${esc(a.title)}</h3><p>${esc(a.objective)}</p></button>`;
  }

  function ring(done, total, label) {
    const r = 32, C = 2 * Math.PI * r, f = total ? Math.min(1, done / total) : 0;
    return `<svg class="ring" viewBox="0 0 76 76" role="img" aria-label="${esc(label || `${done} of ${total}`)}"><circle class="bgc" cx="38" cy="38" r="${r}"/><circle class="fg" cx="38" cy="38" r="${r}" stroke-dasharray="${(C * f).toFixed(1)} ${C.toFixed(1)}"/><text x="38" y="44" text-anchor="middle">${done}/${total}</text></svg>`;
  }

  // Full activity content: used on Today and in the activity sheet.
  function activityBody(a, months, opts = {}) {
    const adapt = LS.engine.adaptForAge(a, months);
    const tab = opts.versionTab || (adapt.level === "standard" ? "standard" : adapt.level);
    return `
      <div class="facts"><span>${icon("clock")}${a.duration} min</span><span>${icon("sprout")}${diffLabel(a.difficulty)}</span><span>${icon("user")}Ages ${Math.floor(a.ageMin / 12)}–${Math.floor(a.ageMax / 12)}</span></div>
      <p><strong>Goal:</strong> ${esc(a.objective)}</p>
      <div class="why"><span class="eyebrow">Why it matters</span><p>${esc(a.why)}</p></div>
      ${adapt.note ? notice("calm", "", adapt.note, "sprout") : ""}
      <div class="stack"><h3>You'll need</h3><ul class="plain">${a.materials.map((m) => `<li>${esc(m)}</li>`).join("")}</ul></div>
      <div class="stack"><h3>Steps</h3><ol class="steps">${a.steps.map((s) => `<li><span>${esc(s)}</span></li>`).join("")}</ol></div>
      <div class="stack"><h3>What you can say</h3><div class="say">${a.say.map((s) => `<q>${esc(s)}</q>`).join("")}</div>
        ${opts.translate ? `<button class="btn ghost small" data-act="translate-say" data-id="${esc(a.id)}">${icon("chat")}Say it in ${esc(opts.translate)}</button><div id="say-translated"></div>` : ""}</div>
      <div class="stack"><h3>Make it fit your child</h3>
        <div class="tabs" role="tablist">
          ${["easier", "standard", "harder"].map((k) => `<button role="tab" aria-selected="${tab === k}" data-act="version-tab" data-tab="${k}">${{ easier: "Easier", standard: "As written", harder: "Challenge" }[k]}</button>`).join("")}
        </div>
        <p>${esc(tab === "easier" ? a.easier : tab === "harder" ? a.harder : "Follow the steps above. Switch tabs for a gentler or more challenging version.")}</p>
        <p class="muted small"><strong>Adapting:</strong> ${esc(a.adapt)}</p></div>
      <div class="stack"><h3>Skills practised</h3><p>${esc(a.learn)}</p><div class="chips">${a.tags.slice(0, 5).map((t) => `<span class="pill">${esc(t.replace(/-/g, " "))}</span>`).join("")}</div></div>
      ${a.safety ? notice("warn", "Safety", a.safety, "shield") : ""}
      ${a.culture && a.culture.length ? `<p class="muted small">Works well for: ${esc(a.culture.join(", "))}</p>` : ""}
      <p class="muted small"><strong>Reflect:</strong> ${esc(a.reflection)}${a.followUp ? `<br><strong>Next time:</strong> ${esc(a.followUp)}` : ""}</p>`;
  }

  // Completion form shared by Today, plans and the activity sheet.
  function completeForm(a, ctx = "") {
    return `<form class="card soft" data-form="complete" data-id="${esc(a.id)}" data-ctx="${esc(ctx)}">
      <h3>How did it go?</h3>
      <div class="stack"><span class="eyebrow">Your child's interest</span>
        <div class="chips" data-group="engagement">${[["loved", "Loved it"], ["ok", "It was okay"], ["not-today", "Not today"]].map(([v, l]) => `<button type="button" class="chip" data-act="pick" data-group="engagement" data-value="${v}" aria-pressed="false">${l}</button>`).join("")}</div></div>
      <div class="stack"><span class="eyebrow">Level</span>
        <div class="chips" data-group="fit">${[["easy", "Too easy"], ["right", "About right"], ["hard", "Too hard"]].map(([v, l]) => `<button type="button" class="chip" data-act="pick" data-group="fit" data-value="${v}" aria-pressed="false">${l}</button>`).join("")}</div></div>
      <label class="field">A quick note (optional)<span class="hint">${esc(a.reflection)}</span><textarea id="reflection-${esc(a.id)}" name="reflection" maxlength="600"></textarea></label>
      <div class="row"><button class="btn primary" type="submit">${icon("check")}Save</button><button class="btn ghost" type="button" data-act="cancel-complete">Cancel</button></div>
    </form>`;
  }

  LS.ui = { esc, icon, brandMark, heroArt, cat, catPill, diffLabel, notice, actCard, ring, activityBody, completeForm };
})();
