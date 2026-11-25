"""Nettoyage, sessions et protocole : les garde-fous contre les fuites et le code silencieux."""

import numpy as np
import pandas as pd

from recommendationsystem.dataset import (
    clean_events,
    flag_heavy_visitor_days,
    item_snapshot,
    sessionize,
)
from recommendationsystem.sessions import (
    build_positions,
    load_positions,
    save_positions,
    temporal_windows,
    validation_halves,
)


def _ev(rows):
    df = pd.DataFrame(rows, columns=["ts", "visitorid", "event", "itemid"])
    df["ts"] = pd.to_datetime(df["ts"])
    df["transactionid"] = pd.array([pd.NA] * len(df), dtype="Int64")
    return df


def test_clean_removes_duplicates_and_heavy_days():
    rows = [("2015-06-01 10:00", 1, "view", 10)] * 2  # doublon exact
    rows += [(f"2015-06-01 1{i % 10}:{i % 60:02d}", 2, "view", 100 + i) for i in range(150)]
    rows += [("2015-06-02 10:00", 2, "view", 5)]  # autre journée du même visiteur : conservée
    clean, report = clean_events(_ev(rows), max_events_per_day=100)
    assert report["duplicates_removed"] == 1
    assert report["heavy_days_rows_removed"] == 150
    assert set(clean.loc[clean.visitorid == 2, "itemid"]) == {5}


def test_heavy_flag_is_per_day_not_per_period():
    rows = [(f"2015-06-{d:02d} 10:{m:02d}", 1, "view", m) for d in range(1, 11) for m in range(20)]
    assert not flag_heavy_visitor_days(_ev(rows), 100).any()  # 200 évts en tout, 20 par jour


def test_sessionize_splits_after_30_minutes():
    df = _ev(
        [
            ("2015-06-01 10:00", 1, "view", 1),
            ("2015-06-01 10:29", 1, "view", 2),
            ("2015-06-01 11:00", 1, "view", 3),  # 31 min après : nouvelle session
            ("2015-06-01 10:05", 2, "view", 4),
        ]
    )
    s = sessionize(df)
    v1 = s[s.visitorid == 1].sort_values("ts").session_id.tolist()
    assert v1[0] == v1[1] != v1[2]
    assert s.groupby("session_id").visitorid.nunique().max() == 1


def test_item_snapshot_never_reads_the_future():
    props = pd.DataFrame(
        {
            "itemid": [1, 1],
            "property": pd.Categorical(["categoryid", "categoryid"]),
            "value": [10.0, 99.0],
            "ts": pd.to_datetime(["2015-06-01", "2015-07-01"]),
        }
    )
    assert item_snapshot(props, pd.Timestamp("2015-06-15")).loc[1, "categoryid"] == 10
    assert item_snapshot(props, pd.Timestamp("2015-07-01")).loc[1, "categoryid"] == 10  # strict
    assert item_snapshot(props, pd.Timestamp("2015-07-02")).loc[1, "categoryid"] == 99


def test_positions_target_is_next_new_item(events):
    w = temporal_windows(events, 14, 14)
    pos = build_positions(events, w.val_start, w.test_start)
    assert len(pos) > 0
    assert all(t not in p for p, t in zip(pos.prefix, pos.target))
    assert pos.ts.min() >= w.val_start
    assert set(pos.target_conv.unique()) <= {0, 1}
    assert (pos.target_bought <= pos.target_conv).all()


def test_positions_conv_flag_matches_events():
    df = _ev(
        [
            ("2015-06-01 10:00", 1, "view", 1),
            ("2015-06-01 10:01", 1, "view", 2),
            ("2015-06-01 10:02", 1, "addtocart", 2),
            ("2015-06-01 10:03", 1, "view", 3),
        ]
    )
    df = sessionize(df)
    pos = build_positions(df, pd.Timestamp("2015-06-01"), pd.Timestamp("2015-06-02"))
    assert pos.target.tolist() == [2, 3]
    assert pos.target_conv.tolist() == [1, 0]
    assert pos.prefix.tolist() == [(1,), (1, 2)]


def test_temporal_windows_are_ordered(events):
    w = temporal_windows(events, 14, 14)
    assert w.start < w.val_start < w.test_start < w.end
    assert (w.test_start - w.val_start).days == 14


def test_validation_halves_split_by_visitor(events):
    w = temporal_windows(events, 14, 14)
    pos = build_positions(events, w.val_start, w.test_start)
    a = validation_halves(pos)
    assert not set(pos.visitorid[a]) & set(pos.visitorid[~a])
    assert 0.5 < a.mean() < 0.9


def test_positions_roundtrip(tmp_path, events):
    w = temporal_windows(events, 14, 14)
    pos = build_positions(events, w.val_start, w.test_start)
    save_positions(pos, tmp_path / "p.parquet")
    back = load_positions(tmp_path / "p.parquet")
    assert back.prefix.tolist() == pos.prefix.tolist()
    assert np.array_equal(back.target.to_numpy(), pos.target.to_numpy())
