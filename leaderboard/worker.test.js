// Run from this folder with `node --test` (Node 22.5 or later, for node:sqlite).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";

import worker from "./worker.js";

const ID = "0123456789abcdef0123456789abcdef";
const OTHER = "f".repeat(32);
const entry = (over = {}) => ({ id: ID, name: "Teal", cells: 3400, extractions: 2, analyses: 5, achievements: 7, ...over });

// A stand-in for D1 over real SQLite: the Worker's own SQL runs, only the calling convention differs.
function service(env = {}) {
  const db = new DatabaseSync(":memory:");
  db.exec(readFileSync(new URL("./schema.sql", import.meta.url), "utf8"));
  const prepare = (sql, args = []) => ({
    bind: (...next) => prepare(sql, next),
    run: async () => ({ results: db.prepare(sql).all(...args) }),
  });
  const batch = async (statements) => {
    const results = [];
    for (const statement of statements) results.push(await statement.run());
    return results;
  };
  const call = async (method, body, path = "/") => {
    const sent = body === undefined ? undefined : typeof body === "string" ? body : JSON.stringify(body);
    const response = await worker.fetch(
      new Request("https://scores.test" + path, { method, body: sent, headers: { "cf-connecting-ip": "203.0.113.7" } }),
      { DB: { prepare, batch }, ...env });
    const text = await response.text();
    return { status: response.status, text, json: JSON.parse(text) };
  };
  const rows = () => db.prepare("SELECT * FROM scores ORDER BY name").all();
  return { db, call, rows };
}

test("join, update and leave, and the id is never sent back", async () => {
  const { call, rows } = service();
  const joined = await call("POST", entry());
  assert.equal(joined.status, 200);
  assert.deepEqual(joined.json, { board: [{ name: "Teal", cells: 3400, extractions: 2, analyses: 5, achievements: 7, you: true }] });

  const other = await call("POST", entry({ id: OTHER, name: "Wren", achievements: 12 }));
  // Most achievements first, and only the caller's own row is marked.
  assert.deepEqual(other.json.board.map((row) => [row.name, row.you]), [["Wren", true], ["Teal", false]]);

  const updated = await call("POST", entry({ cells: 9000 }));
  assert.equal(updated.json.board.find((row) => row.you).cells, 9000);
  assert.equal(rows().length, 2, "an update is not a second row");

  const left = await call("DELETE", { id: ID });
  assert.deepEqual([left.status, left.json], [200, { left: true }]);
  assert.deepEqual(rows().map((row) => row.name), ["Wren"]);
  assert.deepEqual((await call("DELETE", { id: ID })).json, { left: true }, "also when there was no such row");

  for (const answer of [joined, other, updated, left]) {
    assert.ok(!answer.text.includes(ID) && !answer.text.includes(OTHER) && !answer.text.includes('"id"'));
  }
});

test("one person cannot change or remove another's row", async () => {
  const { call, rows } = service();
  await call("POST", entry());
  await call("POST", entry({ id: OTHER, name: "Teal", cells: 1 }));   // the same name is a second row, not an update
  await call("DELETE", { id: "a".repeat(32) });
  assert.deepEqual(rows().map((row) => [row.id, row.cells]), [[ID, 3400], [OTHER, 1]]);
});

test("bad input is refused and writes nothing", async () => {
  const { call, rows } = service();
  for (const method of ["GET", "PUT", "PATCH"]) assert.equal((await call(method)).status, 405);
  assert.equal((await call("POST", entry(), "/board")).status, 405);
  const bad = [
    "{", "null", "[]", '"text"', "",
    entry({ id: ID.toUpperCase() }), entry({ id: ID.slice(1) }), entry({ id: 5 }),
    entry({ cells: -1 }), entry({ cells: 1.5 }), entry({ cells: "3" }), entry({ extractions: 1e13 }),
    entry({ analyses: null }), entry({ achievements: 101 }),
    entry({ name: "   " }), entry({ name: 7 }), entry({ name: "\ud83d" }),
    JSON.stringify(entry()) + " ".repeat(1024),   // over 1 KB, whatever the header claims
    entry({ name: "é".repeat(500) }),             // under 1,024 characters and over 1,024 bytes
  ];
  for (const body of bad) {
    assert.equal((await call("POST", body)).status, 400, JSON.stringify(body));
  }
  assert.equal((await call("DELETE", { id: "not an id" })).status, 400);
  assert.deepEqual(rows(), []);
});

test("too many requests get 429 before anything is read", async () => {
  const keys = [];
  const { call, rows } = service({ LIMIT: { limit: async ({ key }) => (keys.push(key), { success: false }) } });
  assert.equal((await call("POST", entry())).status, 429);
  assert.deepEqual([keys, rows()], [["203.0.113.7"], []]);
});

test("a full board refuses new ids and still takes updates", async () => {
  const { db, call } = service();
  const insert = db.prepare("INSERT INTO scores VALUES (?, 'Filler', 0, 0, 0, 0, datetime('now'), 0)");
  for (let n = 0; n < 499; n++) insert.run(n.toString(16).padStart(32, "0"));
  assert.equal((await call("POST", entry())).status, 200, "the 500th place");
  const full = await call("POST", entry({ id: OTHER }));
  assert.deepEqual([full.status, full.json.board], [409, undefined]);
  assert.equal((await call("POST", entry({ cells: 1 }))).status, 200, "a member can still update");
  await call("DELETE", { id: ID });
  assert.equal((await call("POST", entry({ id: OTHER }))).status, 200, "a place freed by leaving can be taken");
});

test("a hidden row stays hidden after its owner updates", async () => {
  const { db, call, rows } = service();
  await call("POST", entry());
  db.exec("UPDATE scores SET hidden = 1");
  const updated = await call("POST", entry({ cells: 9000 }));
  assert.deepEqual([updated.status, updated.json], [200, { board: [] }]);
  assert.deepEqual(rows().map((row) => [row.cells, row.hidden]), [[9000, 1]]);
  assert.deepEqual((await call("POST", entry({ id: OTHER, name: "Wren" }))).json.board.map((row) => row.name), ["Wren"]);
  await call("DELETE", { id: ID });
  assert.deepEqual(rows().map((row) => row.name), ["Wren"], "hidden or not, leaving deletes the row");
});

test("an entry not refreshed for a year is deleted", async () => {
  const { db, call, rows } = service();
  await call("POST", entry());
  await call("POST", entry({ id: "b".repeat(32), name: "Recent" }));
  db.exec(`UPDATE scores SET updated = datetime('now', '-366 days') WHERE id = '${ID}'`);
  db.exec(`UPDATE scores SET updated = datetime('now', '-364 days') WHERE name = 'Recent'`);
  await call("POST", entry({ id: OTHER, name: "Wren" }));
  assert.deepEqual(rows().map((row) => row.name), ["Recent", "Wren"]);
});

test("opening the page keeps an entry: an update refreshes its date", async () => {
  const { db, call } = service();
  await call("POST", entry());
  db.exec("UPDATE scores SET updated = datetime('now', '-364 days')");
  await call("POST", entry());
  assert.equal(db.prepare("SELECT updated > datetime('now', '-1 day') AS fresh FROM scores").get().fresh, 1);
});

test("a name is cleaned and cut to 24 whole characters", async () => {
  const { call } = service();
  const saved = async (name) => (await call("POST", entry({ name }))).json.board[0].name;
  const letters = "a".repeat(23);
  // A plain 24-unit cut would leave half of the emoji, which the app's table cannot draw.
  assert.equal(await saved(letters + "🙂"), letters + "🙂");
  assert.equal(await saved(letters + "🙂🙂"), letters + "🙂");
  assert.equal(await saved("abc\ud83d"), "abc", "half a character is removed");
  assert.equal(await saved("  Te\u202eal\n\u0007 "), "Teal", "text-direction and control characters are removed");
  assert.equal(await saved("👩‍🔬 Ada"), "👩‍🔬 Ada", "the emoji joiner stays");
  assert.equal(await saved("王文轩 é"), "王文轩 é");
  for (const name of [letters + "🙂", "abc\ud83d", "\ud83d" + letters + "\ude42x"]) {
    assert.ok((await saved(name)).isWellFormed());
  }
});
