// The opt-in leaderboard. POST / saves one entry and returns the board; DELETE / removes one.
// The address is public, so every field is checked. An entry's id is its only secret: whoever
// holds it can change or delete that row, and no answer ever contains one.

const refuse = (status, error) => Response.json({ error }, { status });

// At most 1 KB of JSON, counted as it arrives: Content-Length is only the sender's claim.
async function readJson(request) {
  const chunks = [];
  let size = 0;
  const reader = request.body?.getReader();
  while (reader) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.length;
    if (size > 1024) {
      await reader.cancel();
      return null;
    }
    chunks.push(value);
  }
  try {
    return JSON.parse(await new Blob(chunks).text());
  } catch {
    return null;
  }
}

// Out: control and text-direction characters, and half characters (lone surrogates), which the
// app's table cannot draw. The emoji joiner stays. Then 24 whole characters, never the first
// half of an emoji.
function clean(name) {
  if (typeof name !== "string") return "";
  const kept = name.replace(/[\p{Cc}\p{Cs}\p{Bidi_Control}]/gu, "").trim();
  return [...kept].slice(0, 24).join("").trim();
}

const whole = (n, most = 1e12) => Number.isInteger(n) && n >= 0 && n <= most;

export default {
  async fetch(request, env) {
    if (new URL(request.url).pathname !== "/" || !["POST", "DELETE"].includes(request.method)) {
      return refuse(405, "POST or DELETE / only");
    }
    // Cloudflare counts approximately, and separately in each of its locations: this slows a
    // flood, it is not a firm limit. Optional, so the service still runs without the binding.
    const ip = request.headers.get("cf-connecting-ip") ?? "";
    if (env.LIMIT && !(await env.LIMIT.limit({ key: ip })).success) return refuse(429, "Too many requests");

    const sent = await readJson(request);
    if (typeof sent?.id !== "string" || !/^[0-9a-f]{32}$/.test(sent.id)) return refuse(400, "Bad request");
    if (request.method === "DELETE") {
      await env.DB.prepare("DELETE FROM scores WHERE id = ?").bind(sent.id).run();
      return Response.json({ left: true });
    }

    const name = clean(sent.name);
    const { cells, extractions, analyses, achievements } = sent;
    if (!name || ![cells, extractions, analyses].every((n) => whole(n)) || !whole(achievements, 100)) {
      return refuse(400, "Bad name or totals");
    }
    const [, , read] = await env.DB.batch([
      env.DB.prepare("DELETE FROM scores WHERE updated < datetime('now', '-1 year')"),
      // An update never clears `hidden`: hiding is the moderation, since a deleted entry would
      // come back the next time its owner opened the page.
      // shortcut: a flat cap of 500 entries and no paging, upgrade when real people are turned away.
      env.DB.prepare(
        `INSERT INTO scores (id, name, cells, extractions, analyses, achievements, updated)
         SELECT ?1, ?2, ?3, ?4, ?5, ?6, datetime('now')
         WHERE EXISTS (SELECT 1 FROM scores WHERE id = ?1) OR (SELECT COUNT(*) FROM scores) < 500
         ON CONFLICT (id) DO UPDATE SET name = excluded.name, cells = excluded.cells,
           extractions = excluded.extractions, analyses = excluded.analyses,
           achievements = excluded.achievements, updated = excluded.updated`,
      ).bind(sent.id, name, cells, extractions, analyses, achievements),
      env.DB.prepare(
        `SELECT name, cells, extractions, analyses, achievements, hidden, id = ?1 AS you
         FROM scores WHERE hidden = 0 OR id = ?1 ORDER BY achievements DESC, cells DESC`,
      ).bind(sent.id),
    ]);
    // The caller's own row is read even when hidden, only to tell a refused new id from a saved one.
    if (!read.results.some((row) => row.you)) return refuse(409, "The board is full");
    const board = read.results
      .filter((row) => !row.hidden)
      .map(({ hidden, you, ...row }) => ({ ...row, you: Boolean(you) }));
    return Response.json({ board });
  },
};
