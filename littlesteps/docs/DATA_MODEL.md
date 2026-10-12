# Data model

## Storage layout (MVP)

Each signed-in viewer has a private subtree in the artifact's document store. The platform hides one viewer's subtree from every other viewer, including the artifact's owner. Six documents hold everything:

| Path | Contents |
|---|---|
| `data/users/<id>/profile` | `parentName`, `child { nickname, dob \| ageMonths + ageRecorded, interests[], duration, language, schoolStage, challenges, adaptations }`, `goals[]`, `settings.reminders { school, weekly, habits }`, `sample?`, `createdAt` |
| `data/users/<id>/journal` | `completions[] { id, activityId, date, at, engagement: loved\|ok\|not-today, fit: easy\|right\|hard, reflection }`, `saved[]` (activity ids), `daily { date: activityId }`, `notes[] { id, date, text }`, `weekly[] { week, text }` |
| `data/users/<id>/habits` | `list[] { id, name, when, steps[], on, custom? }`, `logs { date: habitId[] }` |
| `data/users/<id>/plans` | `active { id, goalId, goalName, length, start, paused, days[] { day, date, activityId, altId, revisit, status: pending\|done\|skipped, fit, review, adjusted?, version? }, reviews { day: text } }`, `history[]` |
| `data/users/<id>/school` | `assignments[] { id, title, subject, type, dueDate, note, schoolExpects, materials[], parentPrep[], childCan[], parentHelp[], childExplanation, steps[], ideas[], checklist[] { text, done }, done, source: ai\|template, createdAt }` |
| `data/users/<id>/coach` | `conversations[] { id, title, messages[] { role, content, triage?, source?, partial? }, updatedAt }`, `currentId`, `memory[] { id, text }`, `shareProfile` |

`store.js` keeps each document well below the 256 KiB limit by trimming. It keeps the last 800 completions, 200 notes, 180 days of habit logs, 12 past plans, 80 assignments, and 12 conversations of 30 messages each.

Activities are content, not user data. They ship with the page (`content/activities.js`).

## Normalised schema for a future PostgreSQL backend

| Table | Key columns |
|---|---|
| `users` | id, auth_provider_id, created_at, deleted_at |
| `parent_profiles` | user_id → users, display_name, language |
| `child_profiles` | id, user_id → users, nickname, dob, age_months, age_recorded_on, school_stage, daily_minutes |
| `child_interests` | child_id, interest |
| `development_goals` | child_id, goal_id |
| `activities` | id, title, category, duration, difficulty, objective, why, learn, easier, harder, adapt, reflection, safety, follow_up, published |
| `activity_age_ranges` | activity_id, age_min_months, age_max_months |
| `activity_steps` / `activity_phrases` / `activity_materials` / `activity_tags` | activity_id, position, text |
| `content_review_records` | activity_id, status, reviewer_id, notes, reviewed_at |
| `daily_recommendations` | child_id, date, activity_id |
| `activity_completions` | id, child_id, activity_id, date, engagement, fit |
| `parent_reflections` | completion_id, text |
| `habit_definitions` | id, child_id, name, when_label, steps jsonb, active |
| `habit_logs` | habit_id, date |
| `learning_plans` | id, child_id, goal_id, length, start_date, paused, status |
| `plan_activities` | plan_id, day, date, activity_id, alt_activity_id, status, fit, version |
| `coach_conversations` | id, user_id, title, updated_at |
| `coach_messages` | conversation_id, role, content, triage_level, source, created_at |
| `coach_memory` | id, user_id, text |
| `school_assignments` | id, child_id, title, subject, type, due_date, school_expects, explanation, source, done |
| `assignment_attachments` | id, assignment_id, object_key, mime_type, size, deleted_at (private bucket; photos aren't stored in the MVP) |
| `assignment_checklist_items` | assignment_id, position, text, done |
| `saved_resources` | user_id, activity_id |
| `notification_preferences` | user_id, kind, enabled, time_of_day |

Every child-scoped table is reached through `child_profiles.user_id`. Authorisation checks that ownership on every query.
