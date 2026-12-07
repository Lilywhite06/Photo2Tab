from __future__ import annotations

from contextlib import contextmanager, suppress
from io import BytesIO
from pathlib import Path
from typing import Literal, NamedTuple
import os
import tempfile

import guitarpro
from guitarpro import models as gp
from guitarpro.iobase import GPFileBase


# A column contains the notes played together. An empty column is a rest.
Fret = int | Literal["x"]
Column = tuple[tuple[int, Fret], ...]
Bar = tuple[Column, ...]
DURATIONS = (1, 2, 4, 8, 16, 32, 64)
DURATION_SUFFIXES = {str(value): value for value in DURATIONS}
TAPPING_MARK = "[T]"
BENDS = {
    f"B{semitones}{suffix}": (semitones, bend_type)
    for semitones in (1, 2)
    for suffix, bend_type in (
        ("", gp.BendType.bend), ("R", gp.BendType.bendRelease),
        ("P", gp.BendType.prebend), ("PR", gp.BendType.prebendRelease),
    )
}
SLIDES = {"S": gp.SlideType.shiftSlideTo, "SL": gp.SlideType.legatoSlideTo}
NOTE_EFFECTS = {"H", "P", "V", "Tie", *BENDS, *SLIDES}
ENCODING = "latin-1"  # Round-trip existing GP5 text bytes without changing their encoding.


class NoteMark(NamedTuple):
    column: int
    string: int
    code: str


class TripletGroup(NamedTuple):
    first: int
    last: int
    bracket: bool


class TimedBar(NamedTuple):
    columns: Bar
    durations: tuple[int, ...] | None = None
    tapped_columns: frozenset[int] = frozenset()
    note_marks: tuple[NoteMark, ...] = ()
    dotted_columns: frozenset[int] = frozenset()
    triplets: tuple[TripletGroup, ...] = ()


class Appended(NamedTuple):
    first: int
    last: int


def parse_preview(text: str, *, draft: bool = False) -> list[Bar | TimedBar]:
    """Read notes and optional timing such as /8., /8t3 or /8t3b (with a bracket)."""
    bars = []
    for number, line in enumerate(text.splitlines(), start=1):
        entries = line.split()
        if not entries:
            continue
        if entries == ["-"]:
            bars.append(())
            continue
        timed = not draft and any("/" in entry for entry in entries)
        columns = []
        durations = []
        dotted = set()
        triplet_flags = []
        tapped = set()
        marks = []
        for index, entry in enumerate(entries):
            if entry.endswith(TAPPING_MARK):
                tapped.add(index)
            chord, slash, suffix = entry.removesuffix(TAPPING_MARK).partition("/")
            try:
                if chord == "-" and slash and index not in tapped:
                    columns.append(())
                else:
                    notes = []
                    for token in chord.split("+"):
                        note, codes = _parse_note(token)
                        notes.append(note)
                        marks.extend(NoteMark(index, note[0], code) for code in codes)
                    columns.append(_validate_column(tuple(notes)))
            except ValueError as error:
                raise ValueError(f"第 {number} 行的「{chord}」有误。请检查品位和技法标记。") from error
            if timed:
                base, marker, bracket = suffix.partition("t3")
                is_dotted = base.endswith(".")
                value = DURATION_SUFFIXES.get(base.removesuffix("."))
                if value is None or bracket not in ("", "b"):
                    raise ValueError(f"第 {number} 行的「{entry}」缺少有效时值。请填写 /8、/8.、/8t3 等，或选择草稿时值。")
                durations.append(value)
                if is_dotted:
                    dotted.add(index)
                triplet_flags.append(bracket == "b" if marker else None)
        bar = tuple(columns)
        if timed or tapped or marks:
            bars.append(TimedBar(bar, tuple(durations) if timed else None, frozenset(tapped), tuple(marks),
                                 frozenset(dotted), _triplet_groups(triplet_flags, number)))
        else:
            bars.append(bar)
    return bars


def _triplet_groups(flags: list[bool | None], number: int) -> tuple[TripletGroup, ...]:
    groups = []
    index = 0
    while index < len(flags):
        bracket = flags[index]
        if bracket is None:
            index += 1
            continue
        if flags[index:index + 3] != [bracket] * 3:
            raise ValueError(f"第 {number} 行的三连音缺少组员。每组三项须使用相同的 t3 或 t3b 标记，休止也算一项。")
        groups.append(TripletGroup(index, index + 2, bracket))
        index += 3
    return tuple(groups)


def _parse_note(text: str) -> tuple[tuple[int, Fret], list[str]]:
    pitch, *suffixes = text.split("[")
    string, fret = pitch.split(":")
    if any(not item.endswith("]") or item[:-1] not in NOTE_EFFECTS for item in suffixes):
        raise ValueError("无法识别技法标记。")
    return (int(string), "x" if fret.lower() == "x" else int(fret)), [item[:-1] for item in suffixes]


def _validate_column(notes: Column) -> Column:
    strings = set()
    for string, fret in notes:
        if not 1 <= string <= 6 or string in strings:
            raise ValueError("每组音符的弦号必须在 1 到 6 之间且不能重复。")
        if fret != "x" and not (isinstance(fret, int) and 0 <= fret <= 24):
            raise ValueError("品位须在 0 到 24 之间，消音用 x 表示。")
        strings.add(string)
    if not notes:
        raise ValueError("每组音符至少需要一个弦号和品位。")
    return tuple(sorted(notes))


def _target(file_path: str | Path) -> Path:
    path = Path(file_path).resolve()
    if path.suffix.lower() != ".gp5":
        raise ValueError("请选择扩展名为 .gp5 的目标文件。")
    if not path.parent.is_dir():
        raise ValueError("目标文件夹不存在。")
    return path


def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _read_score(data: bytes) -> gp.Song:
    try:
        song = guitarpro.parse(BytesIO(data), encoding=ENCODING)
    except Exception as error:
        raise ValueError("无法读取这份谱。请选择一份有效的 GP5 文件。") from error
    if not song.versionTuple or song.versionTuple[0] != 5:
        raise ValueError("请选择 GP5 格式的谱。")
    if len(song.tracks) != 1 or len(song.tracks[0].strings) != 6 or song.tracks[0].isPercussionTrack:
        raise ValueError("这个 demo 支持单轨六弦吉他谱。")
    return song


def measure_count(file_path: str | Path) -> int:
    data = _read_bytes(_target(file_path))
    return 0 if data is None else len(_read_score(data).measureHeaders)


def _notes_in(measure: gp.Measure) -> Bar:
    return tuple(
        tuple(sorted((note.string, "x" if note.type == gp.NoteType.dead else note.value) for note in beat.notes))
        for beat in measure.voices[0].beats if beat.notes
    )


def _beat_content(measure: gp.Measure) -> list[tuple]:
    return [
        (beat.start, beat.status, beat.duration, beat.display.forceBracket, beat.display.tupletBracket, beat.effect.slapEffect,
         sorted([(note.string, note.value, note.type, note.effect.hammer,
                          note.effect.vibrato, note.effect.bend, note.effect.slides)
                 for note in beat.notes], key=lambda note: note[0]))
        for beat in measure.voices[0].beats
    ]


def _note_effect(codes: set[str]) -> gp.NoteEffect:
    effect = gp.NoteEffect(
        hammer=bool(codes & {"H", "P"}), vibrato="V" in codes,
        slides=[slide for code, slide in SLIDES.items() if code in codes],
    )
    for code in codes & BENDS.keys():
        semitones, bend_type = BENDS[code]
        # GP5 stores 25 units per quarter tone. PyGuitarPro's point values count those steps.
        quarter_tones = semitones * 2
        end = gp.BendEffect.maxPosition
        prebent = bend_type in (gp.BendType.prebend, gp.BendType.prebendRelease)
        releases = bend_type in (gp.BendType.bendRelease, gp.BendType.prebendRelease)
        points = [gp.BendPoint(0, quarter_tones if prebent else 0)]
        if bend_type == gp.BendType.bendRelease:
            points.append(gp.BendPoint(end // 2, quarter_tones))
        points.append(gp.BendPoint(end, 0 if releases else quarter_tones))
        effect.bend = gp.BendEffect(bend_type, quarter_tones * GPFileBase.bendSemitone, points)
    return effect


def _add_bar(song: gp.Song, bar: TimedBar, preferred: int | None) -> None:
    header = gp.MeasureHeader(number=len(song.measureHeaders) + 1)
    if song.measureHeaders:
        previous = song.measureHeaders[-1]
        header.start = previous.start + previous.length
        header.timeSignature = previous.timeSignature
        header.keySignature = previous.keySignature
    song.addMeasureHeader(header)
    track = song.tracks[0]
    previous = None
    if track.measures:
        previous_beats = track.measures[-1].voices[0].beats
        if previous_beats:
            previous = previous_beats[-1]
    measure = gp.Measure(track, header)
    track.measures.append(measure)
    voice = measure.voices[0]

    length = header.length
    triplets = {i: group for group in bar.triplets for i in range(group.first, group.last + 1)}
    if bar.durations is None:
        units = (preferred,) if preferred else DURATIONS[2:]
        available = [gp.Duration(value=unit) for unit in units]
        duration = next((item for item in available if len(bar.columns) * item.time <= length), None)
        if duration is None:
            raise ValueError(f"第 {header.number} 小节的 {len(bar.columns)} 组音符放不进当前拍号。请缩短草稿时值。")
        durations = [duration] * len(bar.columns)
    else:
        durations = [gp.Duration(value=unit, isDotted=index in bar.dotted_columns,
                                 tuplet=gp.Tuplet(3, 2) if index in triplets else gp.Tuplet())
                     for index, unit in enumerate(bar.durations)]
        ticks = sum(duration.time for duration in durations)
        if ticks != length:
            beats = ticks / gp.Duration.quarterTime
            meter = header.timeSignature
            raise ValueError(f"第 {header.number} 小节的时值合计 {beats:g} 个四分拍，目标拍号为 "
                             f"{meter.numerator}/{meter.denominator.value}。请校对时值或选择草稿。")

    marks = {}
    for mark in bar.note_marks:
        marks.setdefault((mark.column, mark.string), set()).add(mark.code)
    position = header.start
    for index, (column, duration) in enumerate(zip(bar.columns, durations, strict=True)):
        status = gp.BeatStatus.normal if column else gp.BeatStatus.rest
        beat = gp.Beat(voice, start=position, duration=duration, status=status)
        group = triplets.get(index)
        if group is not None and group.bracket:
            beat.display.forceBracket = True
            if index == group.first:
                beat.display.tupletBracket = gp.TupletBracket.start
            elif index == group.last:
                beat.display.tupletBracket = gp.TupletBracket.end
        if index in bar.tapped_columns:
            beat.effect.slapEffect = gp.SlapEffect.tapping
        for string, fret in column:
            codes = marks.get((index, string), set())
            value = 0 if fret == "x" else fret
            note_type = gp.NoteType.dead if fret == "x" else gp.NoteType.normal
            if "Tie" in codes:
                if previous is None or not any(note.string == string and note.value == fret and note.type != gp.NoteType.dead
                                               for note in previous.notes):
                    raise ValueError(f"第 {header.number} 小节的 {string} 弦延音缺少紧邻的同品前音。请核对 [Tie]。")
                note_type = gp.NoteType.tie
            beat.notes.append(gp.Note(beat, string=string, value=value, type=note_type, effect=_note_effect(codes)))
        voice.beats.append(beat)
        previous = beat
        position += duration.time

    remaining = header.start + length - position
    if remaining and any(mark.column == len(bar.columns) - 1 and mark.code in SLIDES for mark in bar.note_marks):
        raise ValueError(f"第 {header.number} 小节的草稿时值会补休止，跨小节滑弦需要紧邻的下一音。请核对时值。")
    for unit in DURATIONS:
        rest = gp.Duration(value=unit)
        while remaining >= rest.time:
            voice.beats.append(gp.Beat(voice, start=position, duration=rest, status=gp.BeatStatus.rest))
            position += rest.time
            remaining -= rest.time
    if remaining:
        raise ValueError(f"第 {header.number} 小节的拍号暂不支持这种草稿时值。")


@contextmanager
def _save_lock(path: Path):
    lock_path = path.with_name(f".{path.name}.photo2tab-lock")
    delete_on_close = getattr(os, "O_TEMPORARY", 0)
    try:
        handle = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR | delete_on_close)
    except FileExistsError as error:
        raise ValueError("另一窗口正在写入这份谱。请等本批保存后再试。") from error
    try:
        yield
    finally:
        os.close(handle)
        if not delete_on_close:
            lock_path.unlink()


def _validate_marks(bars: list[TimedBar]) -> None:
    columns = [dict(column) for bar in bars for column in (bar.columns or ((),))]
    offset = 0
    for number, bar in enumerate(bars, 1):
        if any(index not in range(len(bar.columns)) or not bar.columns[index] for index in bar.tapped_columns):
            raise ValueError(f"本批第 {number} 小节的点弦需要对应一个有音的音组。")
        marks = {}
        for column, string, code in bar.note_marks:
            if column not in range(len(bar.columns)) or code not in NOTE_EFFECTS:
                raise ValueError(f"本批第 {number} 小节有无效的技法标记。")
            marks.setdefault((column, string), set()).add(code)
        for (index, string), codes in marks.items():
            fret = columns[offset + index].get(string)
            if not isinstance(fret, int):
                raise ValueError(f"本批第 {number} 小节的技法需要对应有品位的音符。")
            legato = codes & {"H", "P"}
            slides = codes & SLIDES.keys()
            if len(legato | slides) > 1 or len(codes & BENDS.keys()) > 1:
                raise ValueError(f"本批第 {number} 小节的同一个音有冲突的技法。")
            if legato or slides:
                following = offset + index + 1
                next_fret = columns[following].get(string) if following < len(columns) else None
                distinct = isinstance(next_fret, int) and next_fret != fret
                if slides and not distinct:
                    raise ValueError(f"本批第 {number} 小节的滑弦需要连到下一音组的同弦不同品。请核对 [S] 或 [SL]。")
                if legato and (not distinct or (next_fret > fret) != ("H" in legato)):
                    raise ValueError(f"本批第 {number} 小节的击弦或勾弦缺少相应的下一音。请核对 [H] 或 [P]。")
        offset += max(1, len(bar.columns))


def _validate_timing(bar: TimedBar) -> None:
    count = len(bar.columns)
    if bar.durations is None:
        if bar.dotted_columns or bar.triplets:
            raise ValueError("附点和三连音需要对应明确的基础时值。")
        return
    if len(bar.durations) != count or any(value not in DURATIONS for value in bar.durations):
        raise ValueError("每组音符都需要一个有效时值。")
    if any(index not in range(count) for index in bar.dotted_columns):
        raise ValueError("附点需要对应一个有效音组或休止符。")
    end = -1
    for group in bar.triplets:
        if not (end < group.first < group.last < count and group.last == group.first + 2):
            raise ValueError("每个三连音需要三个连续且不重叠的音组或休止符。")
        end = group.last


def append_measures(
    file_path: str | Path,
    measures: list[Bar | TimedBar],
    duration: int | None = None,
    *,
    check_overlap: bool = False,
) -> Appended:
    """Append a batch, using the given draft duration for bars without timing."""
    if not measures:
        raise ValueError("请保留至少一个要追加的小节。")
    if duration is not None and duration not in DURATIONS:
        raise ValueError("请选择有效的草稿时值。")
    bars = []
    for measure in measures:
        bar = measure if isinstance(measure, TimedBar) else TimedBar(measure)
        columns = tuple(_validate_column(column) if column else () for column in bar.columns)
        _validate_timing(bar)
        bars.append(bar._replace(columns=columns))
    _validate_marks(bars)
    path = _target(file_path)
    with _save_lock(path):
        return _append_locked(path, bars, duration, check_overlap)


def _append_locked(path: Path, bars: list[TimedBar], duration: int | None, check_overlap: bool) -> Appended:
    original = _read_bytes(path)
    if original is None:
        song = gp.Song(title="Photo2Tab", measureHeaders=[], tracks=[])
        song.tracks.append(gp.Track(song, name="Guitar", measures=[]))
    else:
        song = _read_score(original)

    previous_headers = song.measureHeaders[:]
    track = song.tracks[0]
    previous_measures = track.measures[:]
    count = len(previous_headers)
    if any(isinstance(fret, int) and fret > track.fretCount for bar in bars for column in bar.columns for _, fret in column):
        raise ValueError(f"本批有品位超过目标轨道的 {track.fretCount} 品上限。")
    wanted_notes = [tuple(column for column in bar.columns if column) for bar in bars]
    if check_overlap and count:
        limit = min(count, len(bars))
        tail = [_notes_in(measure) for measure in previous_measures[-limit:]]
        for overlap in range(limit, 0, -1):
            if tail[-overlap:] == wanted_notes[:overlap]:
                raise ValueError(f"本批开头 {overlap} 小节和谱尾相同。请确认是否重叠，再点「追加到谱尾」。")

    for bar in bars:
        _add_bar(song, bar, duration)
    wanted_content = [_beat_content(measure) for measure in track.measures[count:]]

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".photo2tab-", suffix=".gp5", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                guitarpro.write(song, handle, version=song.versionTuple or (5, 1, 0), encoding=ENCODING)
            except gp.GPException as error:
                raise ValueError(f"无法保存 GP5。{error}") from error
            handle.flush()
            os.fsync(handle.fileno())
        saved = _read_score(temporary.read_bytes())
        saved_track = saved.tracks[0]
        if saved.measureHeaders[:count] != previous_headers or saved_track.measures[:count] != previous_measures:
            raise ValueError("回读时发现原有小节发生变化，本批暂停保存。")
        new_measures = saved_track.measures[count:]
        if (
            len(saved.measureHeaders) != count + len(bars)
            or saved_track.strings != track.strings
            or [_beat_content(measure) for measure in new_measures] != wanted_content
        ):
            raise ValueError("回读时发现小节内容与本批不一致，请检查识别结果后重试。")
        if _read_bytes(path) != original:
            raise ValueError("保存期间目标文件有更新。请核对最新谱面后再追加。")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            with suppress(FileNotFoundError):
                temporary.unlink()
    return Appended(count + 1, count + len(bars))
