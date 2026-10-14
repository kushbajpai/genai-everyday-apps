# LittleSteps: Your Parenting Mentor

*Small daily actions. Strong foundations for life.*

LittleSteps is a mobile-first parenting app for parents of children aged 2 to 8, tuned first for 3 to 5 year olds and Indian families. It gives one practical, play-based activity a day. It also has an AI Child Coach with safety guardrails, a School Companion that turns school notes into child-led checklists, gentle habit tracking, adaptive 7 and 30 day learning plans, and a private Growth Journey.

The MVP runs as a **claude.ai Artifact**. You publish it once, share the link, and every family who opens it while signed in gets their own private space.

---

## How it runs on Claude's cloud

| Concern | How the MVP handles it |
|---|---|
| Hosting | Published as a claude.ai Artifact (static HTML/CSS/JS, no build step). |
| Sign-in | Viewers' claude.ai accounts. No passwords stored by the app. |
| Database | The Artifact's built-in document store. Each parent's data lives under `data/users/<their id>/…`, which the platform keeps private per viewer. **The owner can't read it either.** |
| AI | The `sample` capability calls Claude on the **viewer's own** Claude account. No API keys exist in the code. |
| File export | The `downloads` capability (the viewer confirms each save). |
| Offline / signed out | Falls back to the browser's `localStorage`, and the coach falls back to curated answers. |

The original brief suggested React, FastAPI and PostgreSQL. It also said to use the platform's integrated backend, database and auth when that is the better fit. For an app you want to share from Claude's cloud right away, it is. The logic is plain, framework-free JavaScript split into pure modules (`engine.js`, `safety.js`). Those modules port directly to a FastAPI and React stack later (see *Roadmap*).

### Sharing with other parents

1. Open the published artifact on claude.ai and use **Share**.
2. Invite people by email, or share with your organisation. Give them **Contributor** access so they can save their own progress. Viewers and Commenters can open the app, but their progress then saves only in their own browser.
3. Each person who opens it sets up their own child. Nobody sees anyone else's data, including you as the owner.
4. The first time someone uses the Coach or the "Read it and make a plan" button, claude.ai asks them to allow the app to use Claude. That usage counts against **their** Claude plan.

---

## Architecture

```mermaid
flowchart LR
  subgraph Browser["Artifact page (viewer's browser)"]
    V[views.js<br/>screens] --> A[app.js<br/>state, events]
    A --> EN[engine.js<br/>recommendations, plans,<br/>progress, validation]
    A --> SF[safety.js<br/>triage, coach rules,<br/>untrusted-doc framing]
    A --> ST[store.js<br/>persistence]
    C[content/*.js<br/>curated library] --> EN
  end
  ST -->|claude.use('db')| DB[(Artifact DB<br/>data/users/&lt;id&gt;/…)]
  ST -.->|fallback| LSO[(localStorage)]
  A -->|claude.use('sample')| CL[Claude<br/>viewer's account]
  A -->|claude.use('downloads')| DL[Save file dialog]
```

| Module | Responsibility |
|---|---|
| `web/js/config.js` | Brand name, tagline, helplines, languages, school stages. Rebrand here. |
| `web/js/content/activities.js` | 72 curated activities in 9 development areas, using the full content model. |
| `web/js/content/guides.js` | A play guide for every activity: what to set up, the exact words to start with, what to do and say at each step, what to try if the child loses interest, and how to finish. |
| `web/js/content/library.js` | Daily themes, default habits, plan goals, coach scenarios, offline coach answers, parent resources. |
| `web/js/engine.js` | Pure logic: age, daily tip engine, adaptive plans, progress summary, content validation, assignment templates, practice sheets, safe Markdown. |
| `web/js/safety.js` | Local crisis triage, which runs before any AI call. Also the coach's standing rules, child-context builder (respects the sharing toggle) and prompt-injection-resistant framing for school documents. |
| `web/js/store.js` | Private per-viewer persistence with debounced, one-at-a-time writes, size compaction, export and wipe. |
| `web/js/ui.js`, `views.js` | Icons, shared components and screens. Every dynamic value is HTML-escaped. |
| `web/js/app.js` | State, routing, event delegation and the Claude-powered features. |

### Folder structure

```
littlesteps/
├── web/                     # Everything that gets published
│   ├── index.html           # Page body (the publisher adds <html>/<head>)
│   ├── css/app.css          # Design tokens (light + dark) and components
│   └── js/
│       ├── config.js
│       ├── content/activities.js
│       ├── content/library.js
│       ├── engine.js  safety.js  store.js
│       └── ui.js  views.js  app.js
├── tests/
│   ├── engine.test.js       # Unit tests (Node's built-in runner)
│   ├── safety.test.js
│   ├── store.test.js
│   └── e2e/                 # Playwright walk-through + coach streaming regression
├── scripts/build_local.py   # Builds web/_local.html for local runs
├── docs/DATA_MODEL.md
├── docs/PRIVACY.md
└── package.json
```

### Main user flows

1. **Onboarding** (under a minute): nickname → date of birth or age → interests and daily time → goals, school stage and language → optional challenges and adaptations. Every step after the nickname and age can be skipped. "Look around with a sample family" loads clearly marked example data.
2. **Today**: a greeting, the child's age and the day's theme, then one recommended activity with materials, steps, words to say, easier and challenge versions, safety notes and a reflection prompt. You can start it step by step, mark it done (interest, level, note), save it, get another idea, ask for a 5-minute one, or pick an area.
3. **Explore**: search and filter 72 activities by area, age fit and duration.
4. **Coach**: scenario chips or a free question → local triage (emergency, safeguarding, parent crisis, self-harm, developmental concern) → streamed answer from Claude using the coach rules and the profile the parent allows. If Claude is unavailable, a curated guide is shown instead.
5. **School**: add an activity → "Read it and make a plan" (Claude extracts requirements from pasted text or a photo, treated as untrusted data) or a template plan → six-part view (expectations, prep, what the child does alone, where help fits, child explanation, checklist). Optional practice sheets (counting, tracing, patterns): each "Make a new one" draws a fresh layout, and "Save as picture" saves an A4 PNG (2480 × 3508 px, marked 300 dpi so it prints at 21 × 29.7 cm). Without a save dialog, the picture is shown on screen so a parent can press and hold to save it.
6. **Habits & Yoga**: a weekly tick grid, routine cards, choose or add habits, and gentle yoga activities.
7. **Learning Plans**: pick a goal → 7 or 30 days, ordered gently from easier to harder. Each "too easy / too hard" note re-levels the next day. Skip, swap, pause and resume, restart, and weekly reviews, all without losing history.
8. **Growth Journey**: neutral counts, areas explored, favourite activity types, a calendar, recent reflections, weekly reflections, private notes and next steps, with a clear "this isn't a clinical measure" notice.
9. **Profile & Settings**: edit the profile and reminders, see where data lives, export it as JSON, or delete everything.
10. **Feedback** (under More): parents rate each part of the app from 1 to 5 stars (or leave it unrated), give an overall rating and add a comment. They can change it later. Feedback is stored at `feedback/<their id>`, which only that parent and the app's owner can read. The owner sees a **Feedback from parents** summary on the same page: average rating, how the ratings are spread, an average for each part, and every response with who sent it. Names come from claude.ai when shown and are never stored (emails aren't available to this app's account); the form tells parents their name will be shown. A **Download spreadsheet** button (owner only) saves every response as a CSV for Excel or Google Sheets. Parents whose access can't save feedback (view-only, or outside visitors on a public link) get a **Copy feedback** button to send it on WhatsApp instead.

### Daily tip engine

`engine.recommend()` filters the curated library by age (±3 months) and preferred duration. It then scores each candidate on today's theme (Mon thinking, Tue language, Wed feelings, Thu movement, Fri creativity, Sat real world, Sun calm), interests and goals. Activities done in the last 14 days score lower, as do tips shown this week. Recent "too easy / too hard" notes shift the preferred difficulty, and a small seeded random factor adds variety. The pick is pinned for the day. If nothing fits, a fixed fallback activity is shown. AI never invents daily activities.

### Content model and editorial checks

Each activity has: `id, title, category, ageMin/ageMax (months), duration, difficulty, interests, tags, objective, why, materials, steps, say, learn, easier, harder, adapt, reflection, safety, followUp, culture, review {status, reviewer, note}, published`.

`engine.validateContent()` runs in the tests and is summarised in Profile → About the library. It checks for:

- missing fields
- age range, duration or difficulty out of bounds
- duplicate ids and titles
- punitive or unsafe wording
- hazards (water, small objects, knives, balloons, and so on) without a safety note

All activities are currently marked `editorial-draft`, pending sign-off by a qualified early-childhood professional.

---

## Run it locally

```bash
cd littlesteps
python3 scripts/build_local.py          # creates web/_local.html
npm run serve                           # http://localhost:8000/_local.html
```

Locally there's no `window.claude`, so data saves to `localStorage` and the Coach uses curated answers. Every other feature works.

## Testing

```bash
npm test                                # 33 unit tests: engine, content checks, safety triage, sanitising, storage
```

Browser tests (Playwright). `tests/e2e/harness.js` simulates the claude.ai viewer: private account storage, a streaming AI reply, AI reading of school notes and translation, and the save-file dialog. Every cloud path can then be tested locally:

```bash
npm i -D playwright && npx playwright install chromium   # once
python3 scripts/build_local.py && npm run serve &
node tests/e2e/flow.js            # quick walk-through, offline mode
node tests/e2e/user-journey.js    # ~60 checks across every screen and action, with AI and account storage
node tests/e2e/edge-cases.js      # view-only access, AI declined or busy, signed out, under-2s, long names, 320px, desktop dark
node tests/e2e/coach-stream.js    # a streamed coach answer stays on screen and is saved
node tests/e2e/feedback.js        # ratings, comment, editing, owner summary, copy fallback
```

## Deploy / publish

The app is published with Claude Code's Artifact tool. The page is `web/index.html`, and every file under `web/css` and `web/js` is published alongside it under the same relative path. The declared capabilities are:

```json
{
  "db": { "rules": [
    { "path": "feedback", "read": "owner", "write": "owner" },
    { "path": "feedback/{self}", "read": "interact", "write": "interact" }
  ] },
  "user": { "scopes": ["profile"] }, "sample": { "images": true }, "downloads": true
}
```

To update it, ask Claude Code to republish `littlesteps/web/index.html` to the existing artifact URL. Saved family data survives republishes.

To rebrand, edit `web/js/config.js`, and the colour tokens at the top of `web/css/app.css`.

---

## Known limits and roadmap

- **Notifications**: an artifact can't send push notifications, so reminders appear in-app on the Today screen. A native or PWA build with a backend would add scheduled push.
- **Content review**: activities need sign-off from a qualified early-childhood reviewer before a public launch. The `review` field and validator are in place for that workflow.
- **Legal**: before any public launch, review the Digital Personal Data Protection Act, 2023 and its rules (verifiable parental consent, purpose limitation) and any other applicable law. This MVP doesn't claim compliance.
- **One child per account** in the MVP. The data model keeps child data in one `profile` document, so multiple children means adding a `children` collection.
- **Multilingual UI**: tips and coaching follow the preferred language (the coach replies in it, and "Say it in …" translates parent phrases). The interface itself is English for now.
- **Porting to FastAPI + PostgreSQL**: `engine.js` and `safety.js` have no DOM dependencies. The documents in `docs/DATA_MODEL.md` map to normalised tables, and the `store.js` interface (`init/save/exportAll/wipe`) is the seam for swapping in a REST client.

*LittleSteps offers general parenting ideas. It isn't a substitute for advice from a paediatrician or qualified specialist.*
