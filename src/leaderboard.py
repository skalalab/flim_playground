"""The opt-in leaderboard's client: what is sent, and joining, refreshing and leaving.

Off for everyone by default. Nothing here runs until someone joins on the progress view
(``src/widgets/progress_widgets.py``), and only that view calls it. The service is the
``leaderboard/`` folder, a Cloudflare Worker. Streamlit-free.
"""
import contextlib
import secrets
import threading

import requests

from src import stats

URL = "https://fp-scores.skala-lab-vault.org/"
# join, sync and leave each re-read the membership inside this one lock: a request still
# running in one tab must not put back an entry that another tab just removed. Not
# stats._LOCK, which would hold up counting for as long as a request takes.
_LOCK = threading.Lock()
_TOTALS = ("cells", "extractions", "analyses", "achievements")
_REFUSED = {400: "That nickname can't be used. Try another.",
            409: "The leaderboard is full right now. Try again another day.",
            429: "Too many tries. Wait a minute, then try again."}


def scores(days):
    """The four totals. The text before joining and the request both use this, so what is
    shown is what is sent."""
    totals = stats.summary(days)
    return {"cells": totals["cells"], "extractions": totals["extractions"],
            "analyses": totals["analyses"], "achievements": len(stats.earned(days))}


def _rows(answer):
    """The board in a well-formed answer, else None.

    Cloudflare's own error page is HTML, and whatever answers in the service's place can say
    anything, so every field is read strictly: nothing here may raise in the page. A total
    must be a whole number the service itself would accept. A name is re-encoded because half
    a character (a lone surrogate) would raise in the table that draws the board.
    """
    try:
        rows = answer.json()["board"]
        if not all(type(row[key]) is int and 0 <= row[key] <= 10**12 for row in rows for key in _TOTALS):
            return None
        return [{"name": row["name"].encode("utf-8", "replace").decode("utf-8"), "you": bool(row["you"]),
                 **{key: row[key] for key in _TOTALS}} for row in rows]
    except Exception:
        return None


def _post(member, days):
    """Send the entry. Returns ``(status, rows)``; ``rows`` is None unless the board came back."""
    entry = {"id": member["id"], "name": member["name"], **scores(days)}
    try:
        answer = requests.post(URL, json=entry, timeout=10)
    except Exception:   # not only RequestException: a malformed redirect raises UnicodeDecodeError
        return 0, None
    return answer.status_code, _rows(answer) if answer.ok else None


def join(name, days):
    """Join as ``name`` and send the first entry. Returns ``(rows, "")``, or ``(None, why)``
    when nobody joined. ``rows`` is None after joining while the service cannot be reached:
    the membership is kept, and the entry appears the next time the progress view opens."""
    name = " ".join(name.split())
    if not name:
        return None, "Type a nickname first."
    with _LOCK:
        member = stats.member()
        if member and member.get("leaving"):
            return None, "Your earlier entry is still being deleted. Reload this page, then join again."
        # A tab opened before another one joined keeps that entry: a second id would strand
        # the first entry on the board with no key left to remove it.
        fresh = member is None
        if fresh:
            member = {"id": secrets.token_hex(16), "name": name}
            try:
                stats.set_member(member)
            except Exception:
                return None, "That nickname can't be saved on this computer. Try another."
        status, rows = _post(member, days)
        if fresh and 400 <= status < 500:
            # The service wrote no row, so there is no entry to keep a key for.
            with contextlib.suppress(Exception):
                stats.set_member(None)
            return None, _REFUSED.get(status, "The leaderboard refused this entry.")
        return rows, ""


def sync(days):
    """Send the totals and return the board's rows, or None when the service cannot be
    reached or answers badly. Sends nothing without a membership or while a removal is pending."""
    with _LOCK:
        member = stats.member()
        if not member or member.get("leaving"):
            return None
        return _post(member, days)[1]


def leave():
    """Delete the entry. True once the service confirms it.

    Until then the membership is kept, marked ``leaving``: its id is the only key to the
    entry, and a failed request, or a Wi-Fi login page answering 200, must not lose it.
    While it is marked, no scores are sent and only this removal is retried. Raises when
    the mark cannot be saved; nothing has been sent then.
    """
    with _LOCK:
        member = stats.member()
        if not member:
            return True
        if not member.get("leaving"):
            stats.set_member({**member, "leaving": True})
        try:
            answer = requests.delete(URL, json={"id": member["id"]}, timeout=10)
            left = answer.ok and answer.json() == {"left": True}
        except Exception:   # as in _post; an answer that is not JSON is a ValueError
            left = False
        if left:
            with contextlib.suppress(Exception):    # still marked, so the next open asks again
                stats.set_member(None)
        return left
