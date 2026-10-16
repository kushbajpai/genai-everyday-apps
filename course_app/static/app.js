/* Course app front-end: hash router, lesson renderer, per-topic tutor chat and quizzes. */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") node.className = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else if (v !== undefined && v !== null && v !== false) node.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) if (c != null) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
    return node;
  };

  // ---------------------------------------------------------------- storage (per-viewer convenience)
  const store = {
    get(key, fallback) {
      try { const v = localStorage.getItem("genai-course:" + key); return v ? JSON.parse(v) : fallback; }
      catch { return fallback; }
    },
    set(key, value) {
      try { localStorage.setItem("genai-course:" + key, JSON.stringify(value)); } catch { /* private mode */ }
    },
  };
  const understood = new Set(store.get("understood", []));
  const quizLog = store.get("quiz", {}); // question id -> {correct, score}
  const chats = store.get("chats", {});  // context key -> [{role, content}]
  const saveChats = () => {
    // Keep storage bounded: last 30 conversations, 30 turns each.
    const keys = Object.keys(chats);
    for (const k of keys.slice(0, Math.max(0, keys.length - 30))) delete chats[k];
    for (const k of Object.keys(chats)) chats[k] = chats[k].slice(-30);
    store.set("chats", chats);
  };

  // ---------------------------------------------------------------- markdown
  const hasMarked = typeof window.marked !== "undefined";
  if (hasMarked) window.marked.setOptions({ gfm: true, breaks: false });

  function renderMarkdown(md) {
    const box = el("div", { class: "md" });
    if (!hasMarked) { box.append(el("pre", {}, md)); return box; }
    const html = window.marked.parse(md || "");
    box.innerHTML = window.DOMPurify ? window.DOMPurify.sanitize(html) : html;
    box.querySelectorAll("pre code").forEach((code) => {
      if (window.hljs && !/language-(text|plaintext|ascii)/.test(code.className)) {
        try { window.hljs.highlightElement(code); } catch { /* unknown language */ }
      }
      const pre = code.parentElement;
      const btn = el("button", { class: "copy-btn", type: "button" }, "copy");
      btn.addEventListener("click", async () => {
        try { await navigator.clipboard.writeText(code.innerText); btn.textContent = "copied"; }
        catch { btn.textContent = "select & copy"; }
        setTimeout(() => (btn.textContent = "copy"), 1400);
      });
      pre.append(btn);
    });
    box.querySelectorAll("a[href^='http']").forEach((a) => { a.target = "_blank"; a.rel = "noopener"; });
    return box;
  }

  // ---------------------------------------------------------------- api
  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
      body: options.body ? JSON.stringify(options.body) : undefined,
    });
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch { /* not json */ }
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return res.json();
  }

  // ---------------------------------------------------------------- state
  const state = { course: null, lessons: new Map(), module: null, lesson: null, ctx: null, totalTopics: 0 };
  const topicKey = (m, l, t) => `${m}/${l}/${t}`;

  function updateProgress() {
    const pct = state.totalTopics ? Math.round((understood.size / state.totalTopics) * 100) : 0;
    $("#progress-fill").style.width = Math.min(pct, 100) + "%";
    $("#progress-label").textContent = `${Math.min(pct, 100)}%`;
  }

  function moduleProgress(mod) {
    let total = 0, done = 0;
    for (const lesson of mod.lessons) for (const t of lesson.topics) {
      total++; if (understood.has(topicKey(mod.id, lesson.key, t.id))) done++;
    }
    return { total, done, pct: total ? Math.round((done / total) * 100) : 0 };
  }

  // ---------------------------------------------------------------- sidebar
  function renderSidebar() {
    const nav = $("#sidebar");
    nav.replaceChildren();
    nav.append(el("div", { class: "nav-lessons", style: "display:block;margin:0 0 4px 0" }, el("a", { href: "#/", class: state.module ? "" : "current" }, "🏠 Course roadmap")));
    for (const tier of state.course.tiers) {
      nav.append(el("div", { class: "tier-label" }, `Tier ${tier.tier} · ${tier.name || ""}`));
      for (const mod of tier.modules) {
        const isActive = state.module === mod.id;
        const wrap = el("div", { class: `nav-module${isActive ? " active open" : ""}` });
        const header = el("button", { type: "button", "aria-expanded": String(isActive) },
          el("span", { class: "nav-num" }, String(mod.number).padStart(2, "0")),
          el("span", { class: "nav-title" }, mod.title));
        header.addEventListener("click", () => {
          if (wrap.classList.contains("open") && state.module !== mod.id) wrap.classList.remove("open");
          else if (state.module !== mod.id) location.hash = `#/m/${mod.id}/${mod.lessons[0]?.key || "01_theory"}`;
          else wrap.classList.toggle("open");
        });
        const list = el("ul", { class: "nav-lessons" });
        for (const lesson of mod.lessons) {
          const done = lesson.topics.length > 0 && lesson.topics.every((t) => understood.has(topicKey(mod.id, lesson.key, t.id)));
          const current = isActive && state.lesson === lesson.key;
          list.append(el("li", {}, el("a", { href: `#/m/${mod.id}/${lesson.key}`, class: current ? "current" : "" },
            el("span", {}, lesson.label || lesson.title), done ? el("span", { class: "done" }, "✓") : null)));
        }
        wrap.append(header, list);
        nav.append(wrap);
      }
    }
  }

  // ---------------------------------------------------------------- home
  function renderHome() {
    state.module = state.lesson = null;
    renderSidebar();
    const main = $("#content");
    main.replaceChildren();
    main.append(el("section", { class: "hero" },
      el("h1", {}, state.course.title),
      el("p", {}, "An industry-grade path from token mechanics to production multi-agent systems. Every module has a deep-dive, production code walkthrough, a hands-on lab, a capstone assignment and a benchmark solution with tests. Use 💬 Ask on any topic to clear doubts with the AI tutor, and 🧠 Reinforce to test yourself.")));
    if (!state.course.tiers.length) {
      main.append(el("div", { class: "empty" }, "No modules found yet. Add module folders under modules/ (see modules/CONTENT_CONTRACT.md) and reload."));
      return;
    }
    const roadmap = el("div", { class: "roadmap" });
    for (const tier of state.course.tiers) {
      const cards = el("div", { class: "cards" });
      for (const mod of tier.modules) {
        const prog = moduleProgress(mod);
        cards.append(el("a", { class: "card", href: `#/m/${mod.id}/${mod.lessons[0]?.key || "01_theory"}` },
          el("span", { class: "num" }, `MODULE ${String(mod.number).padStart(2, "0")}`),
          el("h3", {}, mod.title),
          el("p", {}, mod.summary || ""),
          el("div", { class: "meter", title: `${prog.done}/${prog.total} topics understood` }, el("div", { style: `width:${prog.pct}%` })),
          el("div", { class: "meta" },
            el("span", {}, `${prog.total} topics`),
            el("span", {}, `${mod.quiz_count} questions`),
            mod.estimated_hours ? el("span", {}, `~${mod.estimated_hours}h`) : null)));
      }
      roadmap.append(el("section", { class: "tier" }, el("h2", {}, `Tier ${tier.tier} — ${tier.name || ""}`), cards));
    }
    main.append(roadmap);
    main.scrollTop = 0;
  }

  // ---------------------------------------------------------------- lesson
  async function renderLesson(moduleId, lessonKey, topicId) {
    const mod = state.course.tiers.flatMap((t) => t.modules).find((m) => m.id === moduleId);
    if (!mod) { renderHome(); return; }
    state.module = moduleId; state.lesson = lessonKey;
    renderSidebar();
    const main = $("#content");
    const cacheKey = `${moduleId}/${lessonKey}`;
    let lesson = state.lessons.get(cacheKey);
    if (!lesson) {
      main.replaceChildren(el("p", { class: "chat-empty" }, "Loading…"));
      try { lesson = await api(`/api/modules/${moduleId}/lessons/${lessonKey}`); }
      catch (e) { main.replaceChildren(el("div", { class: "empty" }, `Could not load lesson: ${e.message}`)); return; }
      state.lessons.set(cacheKey, lesson);
    }
    if (state.module !== moduleId || state.lesson !== lessonKey) return; // navigated away meanwhile

    main.replaceChildren();
    main.append(el("div", { class: "crumbs" }, `Module ${mod.number} · ${mod.title}`));
    const head = el("div", { class: "lesson-head" }, el("h1", {}, lesson.title));
    const tabs = el("nav", { class: "lesson-tabs" });
    for (const l of mod.lessons) tabs.append(el("a", { href: `#/m/${moduleId}/${l.key}`, class: l.key === lessonKey ? "active" : "" }, l.label));
    main.append(head, tabs);

    if (lessonKey === mod.lessons[0]?.key) {
      const detail = await api(`/api/modules/${moduleId}`).catch(() => null);
      if (detail?.learning_objectives?.length) {
        main.append(el("div", { class: "objectives" }, el("h4", {}, "Learning objectives"),
          el("ul", {}, detail.learning_objectives.map((o) => el("li", {}, o)))));
      }
    }
    if (lesson.intro) main.append(renderMarkdown(lesson.intro));

    for (const topic of lesson.topics) {
      const key = topicKey(moduleId, lessonKey, topic.id);
      const section = el("section", { class: `topic${understood.has(key) ? " understood" : ""}`, id: `topic-${topic.id}` });
      const doneBtn = el("button", { type: "button", class: `chip${understood.has(key) ? " on" : ""}` }, understood.has(key) ? "✓ Understood" : "Mark understood");
      doneBtn.addEventListener("click", () => {
        if (understood.has(key)) understood.delete(key); else understood.add(key);
        store.set("understood", [...understood]);
        const on = understood.has(key);
        doneBtn.classList.toggle("on", on); doneBtn.textContent = on ? "✓ Understood" : "Mark understood";
        section.classList.toggle("understood", on);
        updateProgress(); renderSidebar();
      });
      const ctx = { moduleId, lessonKey, topicId: topic.id, topicTitle: topic.title, moduleTitle: mod.title, lessonTitle: lesson.title };
      section.append(
        el("div", { class: "topic-head" },
          el("h2", {}, topic.title),
          el("div", { class: "topic-actions" },
            el("button", { type: "button", class: "chip", onclick: () => openPanel(ctx, "ask") }, "💬 Ask"),
            el("button", { type: "button", class: "chip", onclick: () => openPanel(ctx, "quiz") }, "🧠 Quiz me",
              topic.quiz_count ? el("span", { class: "count" }, String(topic.quiz_count)) : null),
            doneBtn)),
        el("div", { class: "topic-body" }, renderMarkdown(topic.markdown)));
      main.append(section);
    }

    const idx = mod.lessons.findIndex((l) => l.key === lessonKey);
    const nav = el("div", { class: "lesson-nav" });
    const prev = mod.lessons[idx - 1], next = mod.lessons[idx + 1];
    nav.append(prev ? el("a", { href: `#/m/${moduleId}/${prev.key}` }, `← ${prev.label}`) : el("span"));
    if (next) nav.append(el("a", { href: `#/m/${moduleId}/${next.key}` }, `${next.label} →`));
    else {
      const all = state.course.tiers.flatMap((t) => t.modules);
      const nm = all[all.findIndex((m) => m.id === moduleId) + 1];
      if (nm) nav.append(el("a", { href: `#/m/${nm.id}/${nm.lessons[0]?.key || "01_theory"}` }, `Next module: ${nm.title} →`));
    }
    main.append(nav);

    if (topicId) document.getElementById(`topic-${topicId}`)?.scrollIntoView({ behavior: "smooth" });
    else main.scrollTop = 0;
  }

  // ---------------------------------------------------------------- panel
  const panel = $("#panel");
  function setTab(name) {
    panel.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    $("#tab-ask").hidden = name !== "ask";
    $("#tab-quiz").hidden = name !== "quiz";
    if (name === "quiz") renderQuiz();
    else $("#ask-input").focus();
  }
  panel.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => setTab(t.dataset.tab)));
  $("#panel-close").addEventListener("click", () => { panel.hidden = true; });

  function openPanel(ctx, tab) {
    const changed = !state.ctx || topicKey(state.ctx.moduleId, state.ctx.lessonKey, state.ctx.topicId) !== topicKey(ctx.moduleId, ctx.lessonKey, ctx.topicId);
    state.ctx = ctx;
    panel.hidden = false;
    $("#panel-context").replaceChildren(
      el("div", {}, `Module · ${ctx.moduleTitle}`),
      el("div", {}, "Topic · ", el("strong", {}, ctx.topicTitle)));
    if (changed) { quiz.reset(); renderChat(); }
    setTab(tab);
  }

  // ---------------------------------------------------------------- tutor chat
  const chatKey = () => topicKey(state.ctx.moduleId, state.ctx.lessonKey, state.ctx.topicId);
  const SUGGESTIONS = [
    "Explain this topic like I'm reviewing a design doc.",
    "What are the most common production pitfalls here?",
    "Show me a minimal Python example.",
    "How would this be asked in an interview?",
  ];

  function renderChat() {
    const box = $("#chat");
    box.replaceChildren();
    const history = chats[chatKey()] || [];
    if (!history.length) box.append(el("p", { class: "chat-empty" }, "Ask anything about this topic — concepts, code, math, trade-offs. The tutor sees this section's material and keeps the conversation per topic."));
    for (const m of history) box.append(messageNode(m.role, m.content));
    const sug = $("#suggestions");
    sug.replaceChildren();
    if (!history.length) for (const s of SUGGESTIONS) sug.append(el("button", { type: "button", class: "chip", onclick: () => ask(s) }, s));
    box.scrollTop = box.scrollHeight;
  }

  function messageNode(role, content) {
    return role === "user" ? el("div", { class: "msg user" }, content) : el("div", { class: "msg assistant" }, renderMarkdown(content));
  }

  let asking = false;
  async function ask(question) {
    question = question.trim();
    if (!question || asking || !state.ctx) return;
    asking = true;
    $("#ask-send").disabled = true;
    $("#suggestions").replaceChildren();
    const key = chatKey();
    const history = chats[key] || [];
    const box = $("#chat");
    box.querySelector(".chat-empty")?.remove();
    box.append(messageNode("user", question));
    const answerNode = el("div", { class: "msg assistant typing" });
    box.append(answerNode);
    box.scrollTop = box.scrollHeight;
    let text = "";
    let failed = false;
    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ module_id: state.ctx.moduleId, lesson: state.ctx.lessonKey, topic_id: state.ctx.topicId, question, history }),
      });
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      let lastRender = 0;
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf("\n\n")) >= 0) {
          const frame = buf.slice(0, idx); buf = buf.slice(idx + 2);
          if (!frame.startsWith("data: ")) continue;
          const payload = frame.slice(6);
          if (payload === "[DONE]") continue;
          const evt = JSON.parse(payload);
          if (evt.error) { failed = true; text += `\n\n**${evt.error}**`; }
          else text += evt.delta;
        }
        const now = performance.now();
        if (now - lastRender > 60) { answerNode.replaceChildren(renderMarkdown(text)); lastRender = now; box.scrollTop = box.scrollHeight; }
      }
    } catch (e) {
      failed = true;
      text = `Could not reach the tutor: ${e.message}`;
      answerNode.classList.add("error");
    }
    answerNode.classList.remove("typing");
    answerNode.replaceChildren(renderMarkdown(text || "_(empty response)_"));
    box.scrollTop = box.scrollHeight;
    if (!failed && text) {
      chats[key] = [...history, { role: "user", content: question }, { role: "assistant", content: text }];
      saveChats();
    }
    asking = false;
    $("#ask-send").disabled = false;
  }

  $("#ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("#ask-input");
    const q = input.value; input.value = "";
    ask(q);
  });
  $("#ask-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#ask-form").requestSubmit(); }
  });
  $("#chat-clear").addEventListener("click", () => { if (state.ctx) { delete chats[chatKey()]; saveChats(); renderChat(); } });

  // ---------------------------------------------------------------- quiz
  const quiz = {
    questions: null, index: 0, scope: "", aiQuestion: null,
    reset() { this.questions = null; this.index = 0; this.aiQuestion = null; },
  };

  async function renderQuiz() {
    const root = $("#quiz");
    root.className = "quiz";
    if (!state.ctx) return;
    if (quiz.questions === null) {
      root.replaceChildren(el("p", { class: "chat-empty" }, "Loading questions…"));
      try {
        const params = new URLSearchParams({ lesson: state.ctx.lessonKey, topic_id: state.ctx.topicId });
        const data = await api(`/api/modules/${state.ctx.moduleId}/quiz?${params}`);
        quiz.questions = data.questions; quiz.scope = data.scope; quiz.index = 0;
      } catch (e) { root.replaceChildren(el("div", { class: "empty" }, e.message)); return; }
    }
    const q = quiz.aiQuestion || quiz.questions[quiz.index];
    root.replaceChildren();
    const scopeNote = quiz.aiQuestion ? "AI-generated for this topic"
      : quiz.scope === "topic" ? "Curated · this topic" : quiz.scope === "lesson" ? "Curated · this lesson" : "Curated · this module";
    const meta = el("div", { class: "quiz-meta" },
      el("span", {}, quiz.aiQuestion ? scopeNote : `${scopeNote} · ${quiz.index + 1} / ${quiz.questions.length}`));
    const genBtn = el("button", { type: "button", class: "chip" }, "✨ New AI question");
    genBtn.addEventListener("click", () => generateQuestion(genBtn));
    const genOpen = el("button", { type: "button", class: "chip" }, "✍️ AI open question");
    genOpen.addEventListener("click", () => generateQuestion(genOpen, "open"));
    meta.append(el("span", { class: "topic-actions" }, genBtn, genOpen));
    root.append(meta);
    if (!q) { root.append(el("div", { class: "empty" }, "No curated questions here yet — generate one with AI.")); return; }
    if (quiz.aiQuestion === null && q.topic && q.topic_id !== state.ctx.topicId) root.append(el("div", { class: "chat-empty" }, `From topic: ${q.topic}`));
    root.append(el("div", { class: "quiz-q" }, renderMarkdown(q.question)));
    const fb = el("div");
    if (q.type === "mcq") renderMcq(root, q, fb); else renderOpen(root, q, fb);
    root.append(fb);
    const nav = el("div", { class: "quiz-actions" });
    if (!quiz.aiQuestion && quiz.questions.length > 1) {
      nav.append(el("button", { type: "button", class: "ghost", onclick: () => { quiz.index = (quiz.index - 1 + quiz.questions.length) % quiz.questions.length; renderQuiz(); } }, "← Prev"));
      nav.append(el("button", { type: "button", class: "ghost", onclick: () => { quiz.index = (quiz.index + 1) % quiz.questions.length; renderQuiz(); } }, "Next →"));
    }
    if (quiz.aiQuestion) nav.append(el("button", { type: "button", class: "ghost", onclick: () => { quiz.aiQuestion = null; renderQuiz(); } }, "Back to curated questions"));
    nav.append(el("button", { type: "button", class: "ghost", onclick: () => setTab("ask") }, "Still unsure? Ask the tutor"));
    root.append(nav);
  }

  function renderMcq(root, q, fb) {
    const name = "opt-" + Math.random().toString(36).slice(2);
    const opts = q.options.map((o, i) => {
      const input = el("input", { type: "radio", name, value: String(i) });
      return el("label", { class: "option" }, input, el("span", {}, renderMarkdown(o)));
    });
    opts.forEach((o) => root.append(o));
    const btn = el("button", { type: "button", class: "primary" }, "Check answer");
    btn.addEventListener("click", async () => {
      const chosen = root.querySelector(`input[name="${name}"]:checked`);
      if (!chosen) { fb.replaceChildren(el("div", { class: "feedback mid" }, "Pick an option first.")); return; }
      const choice = Number(chosen.value);
      let result;
      if (q.local) result = { correct: choice === q.answer, answer: q.answer, explanation: q.explanation };
      else {
        try { result = await api("/api/quiz/check", { method: "POST", body: { question_id: q.id, choice } }); }
        catch (e) { fb.replaceChildren(el("div", { class: "feedback bad" }, e.message)); return; }
        quizLog[q.id] = { correct: result.correct }; store.set("quiz", quizLog);
      }
      opts.forEach((o, i) => { o.classList.toggle("correct", i === result.answer); o.classList.toggle("wrong", i === choice && !result.correct); });
      fb.replaceChildren(el("div", { class: `feedback ${result.correct ? "good" : "bad"}` },
        el("h4", {}, result.correct ? "✓ Correct" : "✗ Not quite"), renderMarkdown(result.explanation || "")));
    });
    root.append(el("div", { class: "quiz-actions" }, btn));
  }

  function renderOpen(root, q, fb) {
    const ta = el("textarea", { rows: "6", placeholder: "Write your answer in your own words…" });
    root.append(ta);
    const btn = el("button", { type: "button", class: "primary" }, "Grade my answer");
    btn.addEventListener("click", async () => {
      const answer = ta.value.trim();
      if (!answer) { fb.replaceChildren(el("div", { class: "feedback mid" }, "Write an answer first.")); return; }
      btn.disabled = true; btn.textContent = "Grading…";
      try {
        const result = q.local
          ? await api("/api/quiz/grade", { method: "POST", body: { module_id: state.ctx.moduleId, lesson: state.ctx.lessonKey, topic_id: state.ctx.topicId, question: q.question, reference_answer: q.reference_answer || "", rubric: q.rubric || [], answer } })
          : await api("/api/quiz/check", { method: "POST", body: { question_id: q.id, answer } });
        if (!q.local) { quizLog[q.id] = { score: result.score }; store.set("quiz", quizLog); }
        const cls = result.score >= 80 ? "good" : result.score >= 40 ? "mid" : "bad";
        const ref = result.reference_answer || q.reference_answer;
        fb.replaceChildren(el("div", { class: `feedback ${cls}` },
          el("h4", {}, `Score `, el("span", { class: "score" }, `${result.score}/100`), ` · ${result.verdict.replace("_", " ")}`),
          renderMarkdown(result.feedback),
          result.missing_points?.length ? el("div", {}, el("strong", {}, "Missing points:"), el("ul", {}, result.missing_points.map((p) => el("li", {}, p)))) : null,
          ref ? el("details", {}, el("summary", {}, "Reference answer"), renderMarkdown(ref)) : null));
      } catch (e) {
        fb.replaceChildren(el("div", { class: "feedback bad" }, e.message));
      }
      btn.disabled = false; btn.textContent = "Grade my answer";
    });
    root.append(el("div", { class: "quiz-actions" }, btn));
  }

  async function generateQuestion(btn, kind = "mcq") {
    const label = btn.textContent;
    btn.disabled = true; btn.textContent = "Generating…";
    try {
      const data = await api("/api/quiz/generate", { method: "POST", body: { module_id: state.ctx.moduleId, lesson: state.ctx.lessonKey, topic_id: state.ctx.topicId, kind } });
      if (data.source === "ai") quiz.aiQuestion = { ...data.question, local: true };
      else {
        quiz.aiQuestion = null;
        const i = quiz.questions?.findIndex((x) => x.id === data.question.id) ?? -1;
        if (i >= 0) quiz.index = i;
        else { quiz.questions = [...(quiz.questions || []), data.question]; quiz.index = quiz.questions.length - 1; }
      }
      renderQuiz();
    } catch (e) {
      btn.textContent = e.message.slice(0, 40);
      setTimeout(() => { btn.textContent = label; btn.disabled = false; }, 2000);
      return;
    }
    btn.disabled = false; btn.textContent = label;
  }

  // ---------------------------------------------------------------- router & boot
  function route() {
    const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
    $("#sidebar").classList.remove("open");
    if (parts[0] === "m" && parts[1]) renderLesson(parts[1], parts[2] || "01_theory", parts[3]);
    else renderHome();
  }

  $("#nav-toggle").addEventListener("click", () => $("#sidebar").classList.toggle("open"));

  async function boot() {
    try {
      const [course, status] = await Promise.all([api("/api/course"), api("/api/status")]);
      state.course = course;
      state.totalTopics = course.tiers.flatMap((t) => t.modules).reduce((n, m) => n + m.lessons.reduce((k, l) => k + l.topics.length, 0), 0);
      const badge = $("#tutor-badge");
      if (status.tutor === "claude") { badge.textContent = `AI tutor · ${status.model}`; badge.classList.add("ai"); }
      else { badge.textContent = "Offline tutor"; badge.classList.add("offline"); badge.title = "Set ANTHROPIC_API_KEY and restart for AI answers, AI-generated questions and AI grading."; }
      updateProgress();
      window.addEventListener("hashchange", route);
      route();
    } catch (e) {
      $("#content").replaceChildren(el("div", { class: "empty" }, `Failed to load the course: ${e.message}`));
    }
  }
  boot();
})();
