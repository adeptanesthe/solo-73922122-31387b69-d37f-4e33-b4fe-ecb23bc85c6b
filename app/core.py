"""Market-data parsing, revision resolution and moving-average replay.

Data model
----------
A market dataset is a list of *revisions*. Every revision is one published
version of one trading day's closing price::

    {"date": "2026-01-05", "published_at": "2026-01-05 16:05:00", "close": 100}

``date`` is the trading day; ``published_at`` is the moment the revision
became available. Both are local wall-clock values in the same time zone
(naive, i.e. no UTC offset in the file). All arithmetic below therefore uses
plain ``datetime``/``date`` comparisons and never mixes time zones.

Two quote streams are compared:

``decision``
    Point-in-time snapshot taken at each trading day's 16:30 decision.
    Every quote used by that decision -- today's close *and* the closes of
    the previous N trading days -- resolves to the last revision published
    at or before 16:30 of the day being decided. A revision published after
    that cut-off on day D is invisible to D's decision, but is visible to
    D+1's decision (including D+1's look-back window).

``final``
    Hindsight quotes: each day resolves to its final (last published)
    revision regardless of publication time.

A trading day for which a stream cannot resolve a quote is *missing* for
that stream. Missing quotes never fabricate a price: the replay carries the
previous position of that stream forward, and positions start flat.

Memory model
------------
Replays stream over the days and keep only per-day results plus a rolling
window sum: O(trading days + records). The N-entry look-back window is
``N`` wide, never materialised per day (the old implementation stored one
window tuple per day, i.e. O(days * N) objects). Window *details* used by
the first-divergence page are recomputed lazily for the single day on
display, so a request's extra memory is O(days + records + N).
"""

from __future__ import annotations

import bisect
import csv
import datetime as dt
import io
import re
from dataclasses import dataclass, field
from typing import Sequence

DECISION_TIME = dt.time(16, 30)

STREAM_DECISION = "decision"
STREAM_FINAL = "final"
STREAMS = (STREAM_DECISION, STREAM_FINAL)

STREAM_LABELS = {
    STREAM_DECISION: "16:30 决策",
    STREAM_FINAL: "最终修订价",
}
STREAM_DESCRIPTIONS = {
    STREAM_DECISION: "16:30 时点可见的最后一版报价（当日与回看窗口同口径）",
    STREAM_FINAL: "每个交易日最后一次修订后的价格",
}

CSV_COLUMNS = ("date", "published_at", "close")
MAX_WINDOW = 500
MAX_UPLOAD_BYTES = 4_000_000

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2})?$")


class DataError(ValueError):
    """Raised for malformed market-data input."""


@dataclass(frozen=True)
class Record:
    date: dt.date
    published_at: dt.datetime
    close: int
    seq: int = 0

    @property
    def published_time(self) -> dt.time:
        return self.published_at.time()


@dataclass(frozen=True)
class Quote:
    """A resolved price version: the price and when it was published."""

    close: int
    published_at: dt.datetime


@dataclass(frozen=True)
class WindowEntry:
    date: dt.date
    quote: Quote | None

    @property
    def missing(self) -> bool:
        return self.quote is None


@dataclass(frozen=True)
class DayResult:
    date: dt.date
    quote: Quote | None
    average: float | None
    position: bool
    carried: bool
    # Back-reference used only to rebuild window detail on demand. It keeps
    # ``window``/``missing_dates`` out of the per-day hot path so a long
    # replay does not allocate O(days * N) window entries.
    _dataset: Dataset | None = field(default=None, repr=False, compare=False)
    _stream: str = field(default="", repr=False, compare=False)
    _window: int = field(default=0, repr=False, compare=False)
    _index: int = field(default=-1, repr=False, compare=False)

    @property
    def window(self) -> tuple[WindowEntry, ...]:
        """The previous-N trading days resolved under this day's rule.

        Computed on demand (O(N)); only the first-divergence page needs it.
        """
        if self._dataset is None or self._index < 0:
            return ()
        return self._dataset.window_entries(
            self._index, self._stream, self._window
        )

    @property
    def missing_dates(self) -> tuple[dt.date, ...]:
        dates: list[dt.date] = []
        if self.quote is None:
            dates.append(self.date)
        dates.extend(entry.date for entry in self.window if entry.missing)
        return tuple(dates)


@dataclass
class ReplayResult:
    stream: str
    window: int
    days: list[DayResult] = field(default_factory=list)

    @property
    def dates(self) -> list[dt.date]:
        return [d.date for d in self.days]

    @property
    def positions(self) -> list[bool]:
        return [d.position for d in self.days]

    @property
    def missing_dates(self) -> list[dt.date]:
        return [d.date for d in self.days if d.quote is None]


@dataclass(frozen=True)
class Divergence:
    index: int
    date: dt.date
    left: DayResult
    right: DayResult


@dataclass
class Dataset:
    days: list[dt.date]
    revisions: dict[dt.date, list[Record]]
    # Revisions in global publication order, used by the streaming replay.
    ordered: list[Record] = field(default_factory=list)

    @property
    def first_day(self) -> dt.date:
        return self.days[0]

    @property
    def last_day(self) -> dt.date:
        return self.days[-1]

    @property
    def record_count(self) -> int:
        return sum(len(rows) for rows in self.revisions.values())

    def decision_moment(self, day: dt.date) -> dt.datetime:
        return dt.datetime.combine(day, DECISION_TIME)

    def resolve(self, day: dt.date, as_of: dt.datetime | None) -> Quote | None:
        """Last revision of ``day`` published at or before ``as_of``.

        ``as_of=None`` means "no cut-off": return the final revision.
        """
        rows = self.revisions.get(day)
        if not rows:
            return None
        if as_of is None:
            chosen = rows[-1]
        else:
            # ``rows`` is ordered by (published_at, seq); bisect_right also
            # includes revisions published exactly at the cut-off.
            index = bisect.bisect_right(
                rows, as_of, key=lambda row: row.published_at
            )
            if index == 0:
                return None
            chosen = rows[index - 1]
        return Quote(close=chosen.close, published_at=chosen.published_at)

    def window_entries(
        self, index: int, stream: str, window: int
    ) -> tuple[WindowEntry, ...]:
        day = self.days[index]
        as_of = self.decision_moment(day) if stream == STREAM_DECISION else None
        start = max(0, index - window)
        return tuple(
            WindowEntry(date=prior, quote=self.resolve(prior, as_of))
            for prior in self.days[start:index]
        )


def _parse_date(value: str, where: str) -> dt.date:
    text = value.strip()
    if not _DATE_RE.match(text):
        raise DataError(f"{where}: 交易日必须为 YYYY-MM-DD，实际为 {value!r}")
    try:
        return dt.date.fromisoformat(text)
    except ValueError as exc:
        raise DataError(f"{where}: 交易日无效 {value!r}：{exc}") from exc


def _parse_datetime(value: str, where: str) -> dt.datetime:
    text = value.strip()
    if not _DATETIME_RE.match(text):
        raise DataError(
            f"{where}: 发布时间必须为 'YYYY-MM-DD HH:MM[:SS]'（不带时区偏移），"
            f"实际为 {value!r}"
        )
    try:
        return dt.datetime.fromisoformat(text.replace(" ", "T", 1))
    except ValueError as exc:
        raise DataError(f"{where}: 发布时间无效 {value!r}：{exc}") from exc


def _parse_close(value: str, where: str) -> int:
    text = value.strip()
    if not text:
        raise DataError(f"{where}: 收盘价为空")
    try:
        number = float(text)
    except ValueError:
        raise DataError(f"{where}: 收盘价必须为整数，实际为 {value!r}") from None
    if not number.is_integer():
        raise DataError(f"{where}: 收盘价必须为整数，实际为 {value!r}")
    return int(number)


def parse_records(text: str) -> list[Record]:
    """Parse a CSV payload into validated revisions.

    Required columns are ``date``, ``published_at`` and ``close``
    (case-insensitive, surrounding whitespace allowed). Extra columns are
    ignored and blank lines skipped. The delimiter is detected from ``,``,
    ``;`` or tab.
    """
    if text is None or not text.strip():
        raise DataError("CSV 内容为空")
    text = text.lstrip("﻿")
    if len(text) > MAX_UPLOAD_BYTES:
        raise DataError(f"CSV 过大（上限 {MAX_UPLOAD_BYTES // 1_000_000} MB）")

    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel

    reader = csv.DictReader(io.StringIO(text), dialect=dialect)
    if reader.fieldnames is None:
        raise DataError("CSV 缺少表头")

    normalized: dict[str, str] = {}
    for name in reader.fieldnames:
        normalized.setdefault((name or "").strip().lower(), name)
    missing = [c for c in CSV_COLUMNS if c not in normalized]
    if missing:
        raise DataError(
            "CSV 表头必须包含 date、published_at、close（缺少："
            + "、".join(missing) + "）"
        )

    records: list[Record] = []
    for offset, row in enumerate(reader, start=2):
        values = {key: (row.get(normalized[key]) or "") for key in CSV_COLUMNS}
        if all(not v.strip() for v in values.values()):
            continue
        where = f"第 {offset} 行"
        day = _parse_date(values["date"], where)
        published = _parse_datetime(values["published_at"], where)
        close = _parse_close(values["close"], where)
        if published.date() < day:
            raise DataError(
                f"{where}: 发布时间 {published} 早于交易日 {day}，"
                "该版本不可能在该日收盘后发布"
            )
        records.append(
            Record(
                date=day, published_at=published, close=close, seq=len(records)
            )
        )

    if not records:
        raise DataError("CSV 没有数据行")
    return records


def build_dataset(records: Sequence[Record]) -> Dataset:
    """Group revisions per trading day, ordered by publication time.

    On an exact publication-time tie the later row in the input wins
    (stable sort by time, then input order).
    """
    if not records:
        raise DataError("没有可回放的行情记录")
    grouped: dict[dt.date, list[Record]] = {}
    ordered = sorted(records, key=lambda r: (r.published_at, r.seq))
    for record in ordered:
        grouped.setdefault(record.date, []).append(record)
    return Dataset(days=sorted(grouped), revisions=grouped, ordered=ordered)


def build_dataset_from_csv(text: str) -> Dataset:
    return build_dataset(parse_records(text))


def _check_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, int):
        raise DataError("均线天数必须为整数")
    if window < 1 or window > MAX_WINDOW:
        raise DataError(f"均线天数必须在 1 到 {MAX_WINDOW} 之间")


def _check_stream(stream: str) -> None:
    if stream not in STREAMS:
        raise DataError(f"未知报价流：{stream!r}")


def _day_result(
    dataset: Dataset,
    stream: str,
    window: int,
    index: int,
    day: dt.date,
    quote: Quote | None,
    average: float | None,
    position: bool,
    carried: bool,
) -> DayResult:
    return DayResult(
        date=day,
        quote=quote,
        average=average,
        position=position,
        carried=carried,
        _dataset=dataset,
        _stream=stream,
        _window=window,
        _index=index,
    )


def _replay_final(dataset: Dataset, window: int) -> ReplayResult:
    """Hindsight stream: every day's quote is its final revision."""
    result = ReplayResult(stream=STREAM_FINAL, window=window)
    days = dataset.days
    finals = [dataset.revisions[day][-1] for day in days]
    closes = [record.close for record in finals]
    position = False
    window_sum = 0
    for index, day in enumerate(days):
        if index > 0:
            window_sum += closes[index - 1]
            leaving = index - 1 - window
            if leaving >= 0:
                window_sum -= closes[leaving]
        quote = Quote(
            close=finals[index].close, published_at=finals[index].published_at
        )
        if index < window:
            average = None
            carried = True
            new_position = position
        else:
            average = window_sum / window
            new_position = quote.close > average
            carried = False
        result.days.append(
            _day_result(
                dataset, STREAM_FINAL, window, index, day,
                quote, average, new_position, carried,
            )
        )
        position = new_position
    return result


def _replay_decision(dataset: Dataset, window: int) -> ReplayResult:
    """16:30 stream: resolve every day at that day's decision cut-off.

    A single forward pointer over the globally publication-ordered revisions
    increments the visible version of each trading day as the cut-off
    advances. Only the rolling window sum is kept; window entry detail is
    rebuilt lazily by :meth:`Dataset.window_entries`.
    """
    result = ReplayResult(stream=STREAM_DECISION, window=window)
    days = dataset.days
    ordered = dataset.ordered
    count = len(days)

    seen_close: list[int | None] = [None] * count
    seen_published: list[dt.datetime | None] = [None] * count
    pointer = 0
    window_sum = 0
    window_missing = 0
    position = False

    for index, day in enumerate(days):
        # Slide the rolling window to [index - window, index). This happens
        # before the cut-off advance so later revisions update a day that is
        # already counted in the window.
        if index > 0:
            added = seen_close[index - 1]
            if added is None:
                window_missing += 1
            else:
                window_sum += added
            leaving = index - 1 - window
            if leaving >= 0:
                removed = seen_close[leaving]
                if removed is None:
                    window_missing -= 1
                else:
                    window_sum -= removed

        as_of = dataset.decision_moment(day)
        start = index - window if index >= window else 0
        while pointer < len(ordered) and ordered[pointer].published_at <= as_of:
            record = ordered[pointer]
            day_index = bisect.bisect_left(days, record.date)
            old = seen_close[day_index]
            in_window = start <= day_index < index
            if in_window:
                if old is None:
                    window_missing -= 1
                else:
                    window_sum -= old
            seen_close[day_index] = record.close
            seen_published[day_index] = record.published_at
            if in_window:
                window_sum += record.close
            pointer += 1

        if seen_close[index] is None:
            quote = None
            average = None
            carried = True
            new_position = position
        else:
            quote = Quote(
                close=seen_close[index], published_at=seen_published[index]
            )
            if index < window or window_missing:
                average = None
                carried = True
                new_position = position
            else:
                average = window_sum / window
                new_position = quote.close > average
                carried = False

        result.days.append(
            _day_result(
                dataset, STREAM_DECISION, window, index, day,
                quote, average, new_position, carried,
            )
        )
        position = new_position

    return result


def replay(dataset: Dataset, window: int, stream: str) -> ReplayResult:
    """Replay a moving-average position series.

    For every trading day ``t`` in the dataset:

    * the day's quote is the last version visible for that stream;
    * the reference average is the simple mean of the quotes of the
      previous ``window`` trading days (today excluded), each resolved
      under the *same* visibility rule (for the decision stream: as of
      ``t`` 16:30);
    * hold (long) when the day's quote is strictly above that average,
      otherwise stay flat;
    * when today's quote is missing, when any previous-window quote is
      missing, or when fewer than ``window`` previous trading days exist,
      no signal is computed and the previous position is carried forward.

    Positions start flat before the first resolvable signal.

    The implementation streams over the days with a rolling window sum, so
    memory is O(days + records) regardless of ``window``; the per-day
    ``DayResult.window`` detail is computed lazily only when requested.
    """
    _check_stream(stream)
    _check_window(window)
    if not dataset.days:
        raise DataError("没有可回放的行情记录")
    if stream == STREAM_DECISION:
        return _replay_decision(dataset, window)
    return _replay_final(dataset, window)


def find_divergence(left: ReplayResult, right: ReplayResult) -> Divergence | None:
    for index, (a, b) in enumerate(zip(left.days, right.days)):
        if a.position != b.position:
            return Divergence(index=index, date=a.date, left=a, right=b)
    return None


def divergence_count(left: ReplayResult, right: ReplayResult) -> int:
    return sum(
        1 for a, b in zip(left.days, right.days) if a.position != b.position
    )


def dataset_to_csv(dataset: Dataset) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for day in dataset.days:
        for record in dataset.revisions[day]:
            writer.writerow(
                [
                    record.date.isoformat(),
                    record.published_at.strftime("%Y-%m-%d %H:%M:%S"),
                    record.close,
                ]
            )
    return buffer.getvalue()
