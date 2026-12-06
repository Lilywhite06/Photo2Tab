import json
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
import unittest

import guitarpro
from guitarpro.models import BeatStatus, NoteType, Song, Track, TupletBracket
from PIL import Image

from recognizer import Measure, recognize
from score import TimedBar, TripletGroup, append_measures


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "recognition-suite"


def _recognized_bar(measure: Measure) -> TimedBar:
    timing = measure.rhythm_marks
    rests = defaultdict(list)
    for index, (before, duration, _) in enumerate(measure.rests):
        rests[before].append((duration, timing is not None and index in timing.dotted_rests))

    columns = []
    durations = []
    dotted = set()
    for index in range(len(measure.columns) + 1):
        for duration, is_dotted in rests[index]:
            if is_dotted:
                dotted.add(len(columns))
            columns.append(())
            durations.append(duration)
        if index < len(measure.columns):
            if timing is not None and index in timing.dotted_notes:
                dotted.add(len(columns))
            columns.append(tuple((note.string, note.fret) for note in measure.columns[index]))
            durations.append(measure.durations[index])
    triplets = tuple(TripletGroup(group.first, group.last, group.bracket) for group in timing.triplets) if timing else ()
    return TimedBar(tuple(columns), tuple(durations), dotted_columns=frozenset(dotted), triplets=triplets)


class RecognitionSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = json.loads((EXAMPLES / "expected.json").read_text(encoding="utf-8"))

    def assert_score_matches_events(self, song):
        self.assertEqual(len(song.tracks), 1)
        self.assertEqual(len(song.measureHeaders), 12)
        for bar, measure in zip(self.expected["bars"], song.tracks[0].measures, strict=True):
            self.assertEqual(measure.number, bar["measure"])
            self.assertEqual(measure.length, 3840)
            events = bar["events"]
            for i, (event, beat) in enumerate(zip(events, measure.voices[0].beats, strict=True)):
                with self.subTest(measure=measure.number, beat=i + 1):
                    notes = sorted([note.string, "x" if note.type == NoteType.dead else note.value] for note in beat.notes)
                    self.assertEqual(notes, event["notes"])
                    self.assertEqual(beat.status, BeatStatus.rest if event["rest"] else BeatStatus.normal)
                    self.assertEqual(beat.startInMeasure, event["start_ticks"])
                    self.assertEqual(beat.duration.time, event["duration_ticks"])
                    self.assertEqual(beat.duration.value, event["base"])
                    self.assertEqual(beat.duration.isDotted, event["dotted"])
                    group = event["triplet_group"]
                    self.assertEqual((beat.duration.tuplet.enters, beat.duration.tuplet.times), (3, 2) if group else (1, 1))
                    self.assertEqual(beat.display.forceBracket, event["bracket"])
                    bracket = TupletBracket.none
                    if event["bracket"] and (i == 0 or events[i - 1]["triplet_group"] != group):
                        bracket = TupletBracket.start
                    elif event["bracket"] and (i + 1 == len(events) or events[i + 1]["triplet_group"] != group):
                        bracket = TupletBracket.end
                    self.assertEqual(beat.display.tupletBracket, bracket)

    def test_reference_score_matches_expected_events(self):
        reference = guitarpro.parse(EXAMPLES / "reference.gp5")
        self.assertEqual(reference.tempo, self.expected["tempo"])
        self.assert_score_matches_events(reference)

    def test_three_image_batches_append_to_one_score(self):
        with NamedTemporaryFile(suffix=".gp5", delete_on_close=False) as handle:
            song = Song(measureHeaders=[], tracks=[])
            song.tracks.append(Track(song, measures=[]))
            guitarpro.write(song, handle, version=(5, 1, 0))
            handle.close()
            for fixture in self.expected["sheets"]:
                with Image.open(EXAMPLES / fixture["image"]) as image:
                    result = recognize(image)
                self.assertEqual(result.warnings, [], fixture["image"])
                first, last = fixture["measures"]
                self.assertEqual(len(result.measures), last - first + 1, fixture["image"])
                for measure in result.measures:
                    self.assertIsNotNone(measure.durations)
                    self.assertNotIn(None, measure.durations)
                    self.assertTrue(all(note.confident for column in measure.columns for note in column))
                bars = [_recognized_bar(measure) for measure in result.measures]
                self.assertEqual(append_measures(handle.name, bars, check_overlap=True), (first, last))
            self.assert_score_matches_events(guitarpro.parse(handle.name))
