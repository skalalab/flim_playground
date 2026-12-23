-- The whole leaderboard: one row per installation that opted in.
-- `id` is the secret that alone can change or delete a row. `updated` is UTC text
-- ('YYYY-MM-DD HH:MM:SS'), so the clean-up commands in wrangler.toml can name a time window.
CREATE TABLE IF NOT EXISTS scores (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  cells INTEGER NOT NULL,
  extractions INTEGER NOT NULL,
  analyses INTEGER NOT NULL,
  achievements INTEGER NOT NULL,
  updated TEXT NOT NULL,
  hidden INTEGER NOT NULL DEFAULT 0
);
