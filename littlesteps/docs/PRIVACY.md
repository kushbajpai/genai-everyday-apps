# Privacy, safety and data handling

This describes how the MVP behaves. It isn't a legal privacy policy. Get a legal review, including of India's Digital Personal Data Protection Act, 2023 and its rules, before any public launch.

## What we collect
- Only what the parent types: child's nickname, date of birth or age, interests, goals, school stage, preferred language, optional challenges and adaptations, activity history, notes, habits, plans, school assignments and coach conversations.
- **Not required, never asked:** photos of the child, voice recordings, school names, addresses, phone numbers.
- School photos (optional) are sent to Claude once to read the instructions and are **not stored**.

## Where it lives
- On claude.ai, signed in: in the artifact's document store, under `data/users/<viewer id>/`. The platform keeps this subtree private to that viewer. Other viewers and the artifact's owner can't read it.
- Signed out, view-only access, or a local file: in that browser's `localStorage` only.
- The app has no other server, and no analytics, advertising or tracking code.

## AI and data sharing
- Coach messages, and school notes the parent chooses to send, go to Claude through the viewer's own claude.ai account. The first use asks for consent.
- The child profile reaches the coach only while **"Use my child's profile to personalise answers"** is on. Off means only age and preferred language are sent.
- Parents can view and delete the coach's remembered facts and past conversations at any time.

## Child safety
- Local triage runs **before** any AI call. Emergencies, possible abuse, parent crisis, child self-harm and developmental regression bring up guidance and helplines straight away (112, CHILDLINE 1098, Tele-MANAS 14416).
- The coach rules forbid diagnosis, physical punishment, shaming, threats and coercive practices, and require a referral to professionals where appropriate.
- Uploaded or pasted school text is wrapped as untrusted data. The model is told to ignore instructions inside it, the wrapper can't be closed early, and the reply is checked against a strict schema before use.
- All rendered text is HTML-escaped. AI replies go through a minimal Markdown renderer that allows no links, images or raw HTML.
- There are no public profiles, leaderboards, messaging, comparisons between children, IQ estimates or behavioural advertising.

## Feedback
- Feedback holds star ratings, an optional comment and the date. It doesn't include the child's name, profile, notes or activity history.
- It is saved at `feedback/<parent's id>`. The access rules let only that parent and the app's owner read it.
- The owner sees who sent each response: the parent's claude.ai name, and email where their organisation allows it. These are looked up from claude.ai when shown and are not stored with the feedback. The feedback form tells parents their name will be shown.
- Only the owner can download the spreadsheet of responses. The owner is responsible for keeping that file private.
- "Delete everything" deletes the parent's feedback too.

## Parent controls
- **Export:** Profile → Export my data (JSON).
- **Delete:** Profile → Delete everything. This removes all six documents from the store, and local storage too. It can't be undone.
- **Retention:** documents are trimmed automatically (see DATA_MODEL.md). Deleting the artifact erases its store.
