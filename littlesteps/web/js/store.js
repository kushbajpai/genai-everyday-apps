// Persistence. Inside claude.ai each signed-in parent's data lives in their own private subtree
// (data/users/<id>/...) of the artifact database, which no other viewer, the owner included, can read.
// Elsewhere (signed out, opened as a plain file) it falls back to this browser's localStorage.
(function () {
  const LS = (globalThis.LS = globalThis.LS || {});
  const KEYS = ["profile", "journal", "habits", "plans", "school", "coach"];
  const LOCAL_PREFIX = "littlesteps:v1:";
  const VIEW_ONLY = "Your access to this app is view-only, so progress saves in this browser. Ask the person who shared it for Contributor access to save to your account.";

  function defaults() {
    return {
      profile: null,
      journal: { completions: [], saved: [], daily: {}, notes: [], weekly: [] },
      habits: { list: JSON.parse(JSON.stringify(LS.DEFAULT_HABITS || [])), logs: {} },
      plans: { active: null, history: [] },
      school: { assignments: [] },
      coach: { conversations: [], currentId: null, memory: [], shareProfile: true },
    };
  }

  // Keep every document comfortably under the 256 KiB per-document limit.
  function compact(key, v) {
    if (!v) return v;
    if (key === "journal") { v.completions = (v.completions || []).slice(-800); v.notes = (v.notes || []).slice(-200); v.weekly = (v.weekly || []).slice(-60);
      const days = Object.keys(v.daily || {}).sort().slice(-120); v.daily = Object.fromEntries(days.map((d) => [d, v.daily[d]])); }
    if (key === "habits") v.logs = LS.util.trimLogs(v.logs, 180);
    if (key === "plans") v.history = (v.history || []).slice(-12);
    if (key === "school") v.assignments = (v.assignments || []).slice(-80);
    // Trim in place: the coach may still hold a reference to a conversation while an answer streams in.
    if (key === "coach") { v.conversations = (v.conversations || []).slice(-12); for (const c of v.conversations) c.messages = (c.messages || []).slice(-30); v.memory = (v.memory || []).slice(-30); }
    return v;
  }

  const store = {
    mode: "loading", // "cloud" | "local" | "memory"
    status: "", // human-readable note when something limits saving
    uid: null,
    db: null,
    data: defaults(),
    dirty: new Set(),
    timer: null,
    flushing: false,
    listeners: [],

    onChange(fn) { this.listeners.push(fn); },
    emit() { for (const fn of this.listeners) try { fn(); } catch (e) { console.error(e); } },

    async init() {
      const c = globalThis.claude;
      let db = null, user = null;
      if (c && typeof c.use === "function") {
        try { [db, user] = await Promise.all([c.use("db"), c.use("user")]); } catch (e) { db = null; }
      }
      let uid = null;
      if (db && user) { try { uid = await user.id(); } catch (e) { uid = null; } }
      if (db && uid) {
        this.db = db; this.uid = uid;
        // A view-only invite can open the app but not save to an account: use this browser from the start.
        let canWrite = null;
        try { canWrite = await user.can("data.write"); } catch (e) { canWrite = null; }
        if (canWrite === false) { this.loadLocal(); this.status = this.status || VIEW_ONLY; return; }
        try {
          const snaps = await Promise.all(KEYS.map((k) => db.doc(this.path(k)).get()));
          const d = defaults();
          snaps.forEach((s, i) => { if (s.exists) d[KEYS[i]] = Object.assign(d[KEYS[i]] || {}, JSON.parse(JSON.stringify(s.data()))); });
          if (d.profile && !d.profile.child) d.profile = null;
          this.data = d; this.mode = "cloud";
          // Nothing in the account yet but progress in this browser (saved while access was view-only,
          // or before signing in): carry it over instead of starting again.
          if (!d.profile) {
            const local = this.readLocal();
            if (local && local.profile && local.profile.child) { this.data = local; for (const k of KEYS) this.save(k); }
          }
          return;
        } catch (e) {
          console.warn("Cloud load failed, using this browser instead", e);
          this.status = "Couldn't reach your saved data, so this visit saves in this browser only.";
        }
      }
      this.loadLocal();
    },

    path(key) { return `data/users/${this.uid}/${key}`; },

    readLocal() {
      try {
        const d = defaults();
        for (const k of KEYS) { const raw = localStorage.getItem(LOCAL_PREFIX + k); if (raw) d[k] = Object.assign(d[k] || {}, JSON.parse(raw)); }
        return d;
      } catch (e) { return null; }
    },

    loadLocal() {
      const d = this.readLocal();
      if (d) { this.mode = "local"; this.data = d; }
      else { this.mode = "memory"; this.data = defaults(); this.status = this.status || "This browser is blocking storage, so changes last only until you close the page."; }
    },

    save(key) {
      this.dirty.add(key);
      clearTimeout(this.timer);
      this.timer = setTimeout(() => this.flush(), 600);
    },

    async flush() {
      if (this.flushing) { this.timer = setTimeout(() => this.flush(), 400); return; }
      this.flushing = true;
      try {
        while (this.dirty.size) {
          const key = this.dirty.values().next().value;
          this.dirty.delete(key);
          this.data[key] = compact(key, this.data[key]);
          await this.write(key, this.data[key]);
        }
      } finally { this.flushing = false; }
    },

    async write(key, value) {
      if (this.mode === "cloud") {
        const body = value == null ? null : JSON.parse(JSON.stringify(value));
        const ref = this.db.doc(this.path(key));
        try { body == null ? await ref.delete() : await ref.set(body); return; }
        catch (e) {
          if (e && e.code === "unavailable") { await new Promise((r) => setTimeout(r, 800 + Math.random() * 800)); try { body == null ? await ref.delete() : await ref.set(body); return; } catch (e2) { e = e2; } }
          if (e && e.code === "quota_exceeded") { this.status = "Your saved space is full. Delete old notes or assignments to keep saving."; this.emit(); return; }
          // A view-only invite can read the page but not save. Keep going in this browser.
          this.status = e && e.code === "invalid_argument" ? VIEW_ONLY : "Saving to your account failed, so progress now saves in this browser.";
          this.mode = "local";
          for (const k of KEYS) this.writeLocal(k, this.data[k]);
          this.emit();
          return;
        }
      }
      this.writeLocal(key, value);
    },

    writeLocal(key, value) {
      if (this.mode === "memory") return;
      try { value == null ? localStorage.removeItem(LOCAL_PREFIX + key) : localStorage.setItem(LOCAL_PREFIX + key, JSON.stringify(value)); }
      catch (e) { this.mode = "memory"; this.status = "This browser is blocking storage, so changes last only until you close the page."; this.emit(); }
    },

    exportAll() {
      return { app: LS.config.productName, exportedAt: new Date().toISOString(), storage: this.mode, data: JSON.parse(JSON.stringify(this.data)) };
    },

    async wipe() {
      clearTimeout(this.timer);
      this.dirty.clear();
      if (this.mode === "cloud") await Promise.all(KEYS.map((k) => this.db.doc(this.path(k)).delete().catch(() => {})));
      try { for (const k of KEYS) localStorage.removeItem(LOCAL_PREFIX + k); } catch (e) { /* storage blocked */ }
      this.data = defaults();
    },

    defaults,
    compact,
  };

  LS.store = store;
})();
