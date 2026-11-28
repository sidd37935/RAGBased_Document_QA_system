import sqlite3

from src.analytics_db import feedback_summary, log_interaction, set_feedback


def test_log_and_feedback_roundtrip(tmp_path):
    db = str(tmp_path / "sub" / "a.db")  # parent folder is created automatically
    i1 = log_interaction("q1", "a1", "model-x", 120, 3, path=db)
    i2 = log_interaction("q2", "a2", "model-x", 340, 0, path=db)
    assert i2 == i1 + 1

    set_feedback(i1, 1, path=db)
    set_feedback(i2, 0, path=db)
    assert feedback_summary(path=db) == {"total": 2, "up": 1, "down": 1}


def test_unrated_interactions_are_counted_but_not_rated(tmp_path):
    db = str(tmp_path / "a.db")
    log_interaction("q", "a", "m", 10, 1, path=db)
    assert feedback_summary(path=db) == {"total": 1, "up": 0, "down": 0}
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT feedback FROM interactions").fetchone()[0] is None