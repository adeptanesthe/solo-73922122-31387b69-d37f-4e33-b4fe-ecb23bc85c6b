"""Tests for parsing, quote resolution, replay and the web pages."""

from __future__ import annotations

import datetime as dt
import re

import pytest
from fastapi.testclient import TestClient

from app.core import (
    DECISION_TIME,
    STREAM_DECISION,
    STREAM_FINAL,
    DataError,
    build_dataset,
    build_dataset_from_csv,
    dataset_to_csv,
    divergence_count,
    find_divergence,
    parse_records,
    replay,
)
from app.store import store
from app.web import app

BASE_DAY = dt.date(2026, 1, 5)
CSV_HEADER = "date,published_at,close"


def weekday(n: int) -> dt.date:
    """The n-th weekday (0-indexed) starting Monday 2026-01-05."""
    result = BASE_DAY
    moved = 0
    while moved < n:
        result += dt.timedelta(days=1)
        if result.weekday() < 5:
            moved += 1
    return result


def day(n: int) -> str:
    return weekday(n).isoformat()


def csv_text(rows) -> str:
    lines = [CSV_HEADER]
    for date, published, close in rows:
        lines.append(f"{date},{published},{close}")
    return "\n".join(lines) + "\n"


def dataset_from(rows):
    return build_dataset(parse_records(csv_text(rows)))


def close_only(n: int, close: int, at: str = "16:05:00"):
    """A single revision on trading day ``n``."""
    return (day(n), f"{day(n)} {at}", close)


def build_series(closes, late=None):
    """One 16:05 revision per day, plus optional extra revisions.

    ``late`` maps a day index to a list of (time, close) extra revisions.
    """
    rows = []
    for i, close in enumerate(closes):
        rows.append(close_only(i, close))
        for published, late_close in (late or {}).get(i, []):
            rows.append((day(i), f"{day(i)} {published}", late_close))
    return dataset_from(rows)


def positions(result):
    return result.positions


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def test_parse_accepts_extra_columns_and_case():
    text = "Date, Published_At, Close, note\n2026-01-05,2026-01-05 16:05:00,100,ok\n"
    records = parse_records(text)
    assert len(records) == 1
    assert records[0].close == 100
    assert records[0].date == dt.date(2026, 1, 5)


def test_parse_accepts_semicolon_delimiter():
    rows = parse_records(
        "date;published_at;close\n2026-01-05;2026-01-05 16:05:00;100\n"
    )
    assert rows[0].close == 100


def test_parse_ignores_blank_lines():
    text = "date,published_at,close\n\n2026-01-05,2026-01-05 16:05:00,100\n\n"
    assert len(parse_records(text)) == 1


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("", "为空"),
        ("   \n\n", "为空"),
        ("date,close\n2026-01-05,100\n", "published_at"),
        ("date,published_at,close\n", "没有数据行"),
        (
            "date,published_at,close\n2026-1-5,2026-01-05 16:05:00,100\n",
            "YYYY-MM-DD",
        ),
        (
            "date,published_at,close\n2026-01-05,2026-01-05T16:05,100\n",
            "YYYY-MM-DD HH:MM",
        ),
        (
            "date,published_at,close\n2026-01-05,2026-01-05 16:05:00,100.5\n",
            "整数",
        ),
        ("date,published_at,close\n2026-01-05,2026-01-05 16:05:00,\n", "为空"),
        ("date,published_at,close\n2026-01-05,2026-01-05 16:05:00,abc\n", "整数"),
        (
            "date,published_at,close\n2026-01-05,2026-01-05 16:05:00+08:00,100\n",
            "YYYY-MM-DD HH:MM",
        ),
        (
            "date,published_at,close\n2026-01-05,2026-01-04 16:05:00,100\n",
            "早于交易日",
        ),
    ],
)
def test_parse_rejects_bad_input(text, fragment):
    with pytest.raises(DataError) as exc:
        parse_records(text)
    assert fragment in str(exc.value)


def test_parse_allows_negative_close():
    rows = parse_records(
        "date,published_at,close\n2026-01-05,2026-01-05 16:05:00,-3\n"
    )
    assert rows[0].close == -3


# --------------------------------------------------------------------------
# Quote resolution
# --------------------------------------------------------------------------

def test_resolve_decision_boundary_is_inclusive_and_late_revision_hidden():
    ds = dataset_from(
        [
            ("2026-01-05", "2026-01-05 16:29:59", 100),
            ("2026-01-05", "2026-01-05 16:30:00", 101),
            ("2026-01-05", "2026-01-05 16:30:01", 102),
        ]
    )
    cutoff = dt.datetime(2026, 1, 5, 16, 30)
    assert ds.resolve(dt.date(2026, 1, 5), cutoff).close == 101
    assert ds.resolve(dt.date(2026, 1, 5), None).close == 102


def test_resolve_returns_none_when_only_late_revisions():
    ds = dataset_from([("2026-01-05", "2026-01-05 16:42:00", 100)])
    assert (
        ds.resolve(dt.date(2026, 1, 5), dt.datetime(2026, 1, 5, 16, 30))
        is None
    )
    assert ds.resolve(dt.date(2026, 1, 5), None).close == 100


def test_resolve_tie_uses_later_input_row():
    ds = dataset_from(
        [
            ("2026-01-05", "2026-01-05 16:05:00", 100),
            ("2026-01-05", "2026-01-05 16:05:00", 101),
        ]
    )
    assert ds.resolve(dt.date(2026, 1, 5), None).close == 101


# --------------------------------------------------------------------------
# Replay semantics
# --------------------------------------------------------------------------

def test_starts_flat_and_needs_full_window():
    ds = build_series([100, 101, 102, 103])
    result = replay(ds, 3, STREAM_FINAL)
    assert result.positions[:3] == [False, False, False]
    assert result.days[0].carried and result.days[1].carried
    assert result.days[3].average == pytest.approx(101.0)
    assert result.days[3].position is True


def test_signal_is_strictly_above():
    ds = build_series([100, 100, 100, 100])
    result = replay(ds, 2, STREAM_FINAL)
    assert result.days[2].average == pytest.approx(100.0)
    assert result.days[2].position is False


def test_late_revision_hidden_from_same_day_decision():
    ds = build_series([100, 100, 100, 100], late={2: [("18:00", 130)]})
    left = replay(ds, 2, STREAM_DECISION)
    right = replay(ds, 2, STREAM_FINAL)
    assert left.days[2].quote.close == 100
    assert right.days[2].quote.close == 130
    assert left.days[2].position is False
    assert right.days[2].position is True
    first = find_divergence(left, right)
    assert first is not None
    assert first.index == 2 and first.date == weekday(2)


def test_late_revision_feeds_next_day_decision_window():
    ds = build_series([100, 100, 90, 140], late={2: [("18:00", 130)]})
    left = replay(ds, 1, STREAM_DECISION)
    right = replay(ds, 1, STREAM_FINAL)
    assert left.days[3].window[0].quote.close == 130
    assert right.days[3].window[0].quote.close == 130
    assert left.days[3].position is True
    assert right.days[3].position is True


def test_missing_current_quote_carries_previous_position():
    # Day 2 only publishes at 17:00, so no quote at its own 16:30 decision.
    ds = dataset_from(
        [
            close_only(0, 100),
            close_only(1, 100),
            (day(2), f"{day(2)} 17:00:00", 100),
            close_only(3, 110),
        ]
    )
    result = replay(ds, 1, STREAM_DECISION)
    assert result.days[2].quote is None
    assert result.days[2].carried
    assert result.days[2].position is False  # carried from day 1 (flat)


def test_carried_position_is_not_reset_to_flat():
    # Build a long position first, then a missing day must keep holding.
    ds = dataset_from(
        [
            close_only(0, 100),
            close_only(1, 100),
            close_only(2, 120),
            (day(3), f"{day(3)} 17:00:00", 120),
            close_only(4, 120),
        ]
    )
    result = replay(ds, 1, STREAM_DECISION)
    assert result.days[2].position is True
    assert result.days[3].quote is None
    assert result.days[3].position is True
    assert result.days[3].carried


def test_missing_window_quote_carries_position():
    # Day 1's only revision is published late, after day 3's 16:30 decision.
    ds = dataset_from(
        [
            close_only(0, 100),
            (day(1), f"{day(3)} 17:00:00", 100),
            close_only(2, 100),
            close_only(3, 200),
        ]
    )
    result = replay(ds, 2, STREAM_DECISION)
    # Day 3's window is days 1 and 2; day 1 has no 16:30 quote.
    assert result.days[3].average is None
    assert result.days[3].carried
    assert result.days[3].position == result.days[2].position
    assert weekday(1) in result.days[3].missing_dates


def test_missing_window_quote_still_present_in_final_stream():
    ds = dataset_from(
        [
            close_only(0, 100),
            (day(1), f"{day(3)} 17:00:00", 100),
            close_only(2, 100),
            close_only(3, 200),
        ]
    )
    result = replay(ds, 2, STREAM_FINAL)
    assert result.days[3].average == pytest.approx(100.0)
    assert result.days[3].position is True


def test_replay_window_validation():
    ds = build_series([100, 101])
    for bad in (0, -1, 501):
        with pytest.raises(DataError):
            replay(ds, bad, STREAM_FINAL)
    with pytest.raises(DataError):
        replay(ds, 1, "nope")
    with pytest.raises(DataError):
        replay(ds, True, STREAM_FINAL)


def test_changing_window_keeps_dataset_and_changes_average():
    ds = build_series([100, 101, 102, 103, 104, 105])
    one = replay(ds, 1, STREAM_FINAL)
    three = replay(ds, 3, STREAM_FINAL)
    assert len(one.days) == len(three.days) == 6
    assert one.days[5].average == pytest.approx(104.0)
    assert three.days[5].average == pytest.approx((102 + 103 + 104) / 3)
    assert ds.record_count == 6


def test_dataset_csv_roundtrip():
    ds = build_series([100, 101], late={0: [("17:00", 99)]})
    text = dataset_to_csv(ds)
    rebuilt = build_dataset_from_csv(text)
    assert rebuilt.record_count == ds.record_count
    assert rebuilt.days == ds.days


# --------------------------------------------------------------------------
# Web
# --------------------------------------------------------------------------

@pytest.fixture()
def client():
    store.clear()
    return TestClient(app)


def _load_sample(client):
    store.clear()
    response = client.post("/load-sample", follow_redirects=False)
    assert response.status_code == 303
    match = re.search(r"/session/([^/]+)/replay", response.headers["location"])
    assert match
    return match.group(1)


def test_index_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "导入行情数据" in response.text
    assert "载入内置样例" in response.text


def test_sample_load_and_replay(client):
    sid = _load_sample(client)
    response = client.get(f"/session/{sid}/replay", params={"window": 3})
    assert response.status_code == 200
    assert "并排回放" in response.text
    assert "N = <strong>3</strong>" in response.text
    assert "首次仓位分歧" in response.text
    response = client.get(f"/session/{sid}/replay", params={"window": 999})
    assert response.status_code == 200
    assert "均线天数必须在 1 到 500 之间" in response.text
    response = client.get(f"/session/{sid}/replay", params={"window": "abc"})
    assert "均线天数必须为整数" in response.text


def test_divergence_page_uses_uploaded_data(client):
    rows = [
        close_only(0, 100),
        close_only(1, 100),
        close_only(2, 100),
        (day(2), f"{day(2)} 18:00:00", 130),
        close_only(3, 100),
        close_only(4, 100),
    ]
    response = client.post(
        "/load",
        files={"file": ("custom.csv", csv_text(rows).encode(), "text/csv")},
        follow_redirects=False,
    )
    assert response.status_code == 303
    sid = re.search(r"/session/([^/]+)/", response.headers["location"]).group(1)
    page = client.get(f"/session/{sid}/divergence", params={"window": 2})
    assert page.status_code == 200
    assert "首次仓位分歧" in page.text
    assert day(2) in page.text
    assert "18:00" in page.text
    assert "130" in page.text


def test_upload_rejects_bad_csv(client):
    response = client.post(
        "/load",
        files={"file": ("bad.csv", b"a,b\n1,2\n", "text/csv")},
        follow_redirects=False,
    )
    assert response.status_code == 400
    assert "published_at" in response.text


def test_upload_without_file(client):
    response = client.post("/load", follow_redirects=False)
    assert response.status_code == 400


def test_unknown_session_and_download(client):
    assert client.get("/session/nope/replay").status_code == 404
    sid = _load_sample(client)
    response = client.get(f"/session/{sid}/data.csv")
    assert response.status_code == 200
    assert response.text.startswith("date,published_at,close")


def test_healthz(client):
    response = client.get("/healthz")
    assert response.json()["status"] == "ok"


# --------------------------------------------------------------------------
# Pagination, jump-to-day and whole-range statistics
# --------------------------------------------------------------------------

def _load_csv(client, text, name="data.csv"):
    store.clear()
    response = client.post(
        "/load",
        files={"file": (name, text.encode(), "text/csv")},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return re.search(r"/session/([^/]+)/", response.headers["location"]).group(1)


def _row_html(html: str, index: int) -> str:
    marker = f"#{index}</span>"
    start = html.rindex("<tr", 0, html.index(marker))
    return html[start:html.index("</tr>", html.index(marker))]


def _left_position(seg: str) -> bool:
    left = seg.split("right-cell")[0]
    assert "tag carry" not in left or "tag" in left
    return "tag hold" in left


def _flat_series(n: int, close: int = 100):
    return dataset_from([close_only(i, close) for i in range(n)])


def test_page_shows_at_most_100_days_and_whole_range_stats(client):
    # 250 trading days, one divergence on the last day only.
    rows = [close_only(i, 100) for i in range(249)]
    rows.append((day(249), f"{day(249)} 16:05:00", 100))
    rows.append((day(249), f"{day(249)} 18:00:00", 300))
    ds = dataset_from(rows)
    sid = _load_csv(client, dataset_to_csv(ds))
    page = client.get(f"/session/{sid}/replay", params={"window": 2, "page": 1})
    assert page.status_code == 200
    assert page.text.count('class="date"') == 100
    # Stats must be whole-range, not page-local: divergence is on day 250.
    assert "仓位分歧天数</div><div class=\"v\">1</div>" in page.text
    assert "首次仓位分歧：" in page.text and str(day(249)) in page.text
    assert "第 1–100 个交易日，共 250 个" in page.text
    assert "第 1 / 3 页" in page.text


def test_page_three_has_the_tail_and_no_more_than_100(client):
    rows = [close_only(i, 100) for i in range(250)]
    sid = _load_csv(client, csv_text(rows))
    page = client.get(f"/session/{sid}/replay", params={"window": 1, "page": 3})
    assert page.text.count('class="date"') == 50
    assert "第 201–250 个交易日，共 250 个" in page.text


def test_jump_to_trading_day_number_and_date(client):
    rows = [close_only(i, 100) for i in range(250)]
    sid = _load_csv(client, csv_text(rows))
    by_number = client.get(f"/session/{sid}/replay", params={"window": 1, "jump": 105})
    assert str(day(104)) in by_number.text
    assert "#105" in by_number.text
    assert "第 101–200 个交易日" in by_number.text
    by_date = client.get(
        f"/session/{sid}/replay", params={"window": 1, "jump": day(104)}
    )
    assert "第 101–200 个交易日" in by_date.text
    assert day(104) in by_date.text


def test_jump_out_of_range_is_reported(client):
    rows = [close_only(i, 100) for i in range(150)]
    sid = _load_csv(client, csv_text(rows))
    page = client.get(f"/session/{sid}/replay", params={"window": 1, "jump": 151})
    assert page.status_code == 200
    assert "交易日序号必须在 1 到 150 之间" in page.text
    page = client.get(
        f"/session/{sid}/replay", params={"window": 1, "jump": "2027-01-01"}
    )
    assert "不是已载入数据中的交易日" in page.text


def test_page_number_clamps_to_last_page(client):
    rows = [close_only(i, 100) for i in range(150)]
    sid = _load_csv(client, csv_text(rows))
    page = client.get(f"/session/{sid}/replay", params={"window": 1, "page": 99})
    assert "第 101–150 个交易日" in page.text
    page = client.get(f"/session/{sid}/replay", params={"window": 1, "page": "x"})
    assert "页码必须为整数" in page.text


def test_missing_day_after_page_boundary_carries_previous_page_position(client):
    """A missing day on page 2 must carry the position from page 1."""
    rows = [
        close_only(0, 100),
        close_only(1, 100),
        close_only(2, 200),  # rise -> decision holds on day 3
    ]
    # Stay long for the rest of the dataset so that day 101 on page 2 (whose
    # 16:30 quote is missing) must carry a long position from day 100 on page 1.
    rows.extend(close_only(i, 500 + i) for i in range(3, 150))
    # Trading day 101 (index 100, first row of page 2) has only a late quote,
    # so the 16:30 stream is missing there and must stay long from day 100.
    rows = [r for r in rows if not (r[0] == day(100))]
    rows.append((day(100), f"{day(100)} 18:00:00", 1000))
    ds = dataset_from(rows)
    sid = _load_csv(client, dataset_to_csv(ds))

    left = replay(ds, 2, STREAM_DECISION)
    assert left.days[99].position is True
    assert left.days[100].quote is None and left.days[100].carried
    assert left.days[100].position is True  # carried from index 99 (page 1)

    page1 = client.get(f"/session/{sid}/replay", params={"window": 2, "page": 1})
    page2 = client.get(f"/session/{sid}/replay", params={"window": 2, "page": 2})
    assert _left_position(_row_html(page1.text, 100)) is True
    seg = _row_html(page2.text, 101)
    assert "缺价" in seg.split("right-cell")[0]
    assert "tag carry" in seg
    assert _left_position(seg) is True


def test_old_divergence_link_keeps_its_window(client):
    rows = [close_only(i, 100) for i in range(20)]
    rows.append((day(20), f"{day(20)} 16:05:00", 100))
    rows.append((day(20), f"{day(20)} 18:00:00", 300))
    sid = _load_csv(client, csv_text(rows))
    div = client.get(f"/session/{sid}/divergence", params={"window": 5})
    assert "N = <strong>5</strong>" in div.text
    assert day(20) in div.text
    # Changing N on the replay page does not change what an old link resolves to.
    client.get(f"/session/{sid}/replay", params={"window": 1})
    div_again = client.get(f"/session/{sid}/divergence", params={"window": 5})
    assert "N = <strong>5</strong>" in div_again.text
    assert day(20) in div_again.text


def test_divergence_page_recomputes_window_detail_from_same_n(client):
    rows = [
        close_only(0, 100),
        close_only(1, 100),
        (day(2), f"{day(2)} 17:00:00", 120),  # decision missing on day 2
        close_only(3, 100),
        close_only(4, 100),
    ]
    sid = _load_csv(client, csv_text(rows))
    div = client.get(f"/session/{sid}/divergence", params={"window": 2})
    assert div.status_code == 200
    assert "回看窗口（前 2 个交易日" in div.text
    assert "该日缺价" in div.text
    assert "该日缺价日期" in div.text
    # Each side must show its own look-back window for the same day and N.
    assert "采用收盘价" in div.text
    # The look-back window of the first divergence lists every prior day.
    for i in range(2):
        assert str(day(i)) in div.text
    # Quote resolution in the detail matches the same N the page reports.
    ds = dataset_from(rows)
    first = find_divergence(
        replay(ds, 2, STREAM_DECISION), replay(ds, 2, STREAM_FINAL)
    )
    assert first is not None
    for entry in first.left.window:
        assert str(entry.date) in div.text
    # The final stream's window on the same day uses the later revision of day 2.
    assert "120" in div.text
    # Switching N later does not change the detail of an already-open link.
    client.get(f"/session/{sid}/replay", params={"window": 5})
    again = client.get(f"/session/{sid}/divergence", params={"window": 2})
    assert "回看窗口（前 2 个交易日" in again.text


def test_replay_window_still_bounded_after_pagination(client):
    rows = [close_only(i, 100) for i in range(5)]
    sid = _load_csv(client, csv_text(rows))
    for bad in ("0", "501", "-3"):
        page = client.get(f"/session/{sid}/replay", params={"window": bad})
        assert page.status_code == 200
        assert "均线天数必须在 1 到 500 之间" in page.text

