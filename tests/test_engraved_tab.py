import unittest
from pathlib import Path
from tempfile import NamedTemporaryFile

import guitarpro
from guitarpro.models import BeatStatus, BendType, NoteType, SlapEffect, SlideType, Song, TupletBracket
from PIL import Image, ImageDraw, ImageFont, ImageOps

from engraved_effects import find_engraved_techniques
from recognizer import recognize
from samples import SAMPLE_NOTES, sample_image
from score import append_measures, parse_preview
from techniques import find_tapping


FIRST_BAR = (((2, 9), (4, 6), (5, 7)), ((2, "x"), (4, "x")), ((1, 11),))
SECOND_BAR = (((1, 7),), ((3, 8),), ((2, 12), (3, 13), (4, 13)))


def engraved_tab(*, second_part_has_notes=False):
    """Draw two bars with a linked staff, a clef, meter, stems and beams."""
    image = Image.new("RGB", (950, 410), "white")
    draw = ImageDraw.Draw(image)
    left, middle, right = 48, 480, 918
    upper, lower, spacing = 42, 242, 26
    fret_font = ImageFont.truetype("arial.ttf", 28)
    clef_font = ImageFont.truetype("arial.ttf", 37)
    meter_font = ImageFont.truetype("arialbd.ttf", 48)

    for top in (upper, lower):
        bottom = top + 5 * spacing
        for index in range(6):
            y = top + index * spacing
            draw.line((left, y, right, y), fill="#a2a2a2", width=2)
        for x in (left, middle, right):
            draw.line((x, top, x, bottom), fill="black", width=2)
        for index, letter in enumerate("TAB", 1):
            draw.text((83, top + index * spacing), letter, fill="black", font=clef_font, anchor="mm")
        for offset in (41, 79):
            draw.text((136, top + offset), "4", fill="black", font=meter_font, anchor="mm")
    draw.line((left, upper, left, lower + 5 * spacing), fill="black", width=3)

    def draw_note(x, top, string, fret):
        y = top + (string - 1) * spacing
        value = str(fret)
        a, b, c, d = draw.textbbox((0, 0), value, font=fret_font)
        origin = (round(x - (a + c) / 2), round(y - (b + d) / 2))
        ox, oy = origin
        draw.rectangle((ox + a - 3, oy + b - 2, ox + c + 3, oy + d + 2), fill="white")
        draw.text(origin, value, fill="black", font=fret_font)

    for bar_index, (columns, xs) in enumerate(((FIRST_BAR, (215, 307, 407)), (SECOND_BAR, (565, 690, 811)))):
        beam = upper + 5 * spacing + 38
        draw.line((xs[0], beam, xs[-1], beam), fill="black", width=5)
        secondary = beam - 12
        if bar_index == 0:
            draw.line((xs[1], secondary, xs[2], secondary), fill="black", width=5)
        else:
            draw.line((xs[0], secondary, xs[0] + 17, secondary), fill="black", width=5)
            draw.line((xs[2] - 17, secondary, xs[2], secondary), fill="black", width=5)
        for x, column in zip(xs, columns, strict=True):
            y = upper + (column[0][0] - 1) * spacing
            draw.line((x, y + 6, x, beam), fill="black", width=2)
            for string, fret in column:
                draw_note(x, upper, string, fret)

    rest_y = lower + 2 * spacing + 1
    for x in (215, 565):
        draw.rectangle((x - 9, rest_y, x + 9, rest_y + 7), fill="black")
    if second_part_has_notes:
        draw_note(307, lower, 2, 7)
    return image


def note_rows(result):
    return tuple(tuple(tuple((note.string, note.fret) for note in column) for column in bar.columns)
                 for bar in result.measures)


class EngravedTabTests(unittest.TestCase):
    def test_keeps_two_bars_with_dead_notes_and_ignores_parallel_rests(self):
        result = recognize(engraved_tab())
        self.assertEqual(note_rows(result), (FIRST_BAR, SECOND_BAR))
        self.assertEqual([bar.durations for bar in result.measures], [(8, 16, 16), (16, 8, 16)])
        self.assertTrue(all(note.confident for bar in result.measures for column in bar.columns for note in column))
        self.assertTrue(result.warnings, "A parallel-track selection requires review before automatic append")

    def test_reads_dark_tab_with_playhead_open_edge_and_stem_dots(self):
        image = Image.new("RGB", (720, 260), "#15171a")
        draw = ImageDraw.Draw(image)
        top, spacing, beam = 60, 24, 238
        bottom = top + 5 * spacing
        ink = "#dedede"
        font = ImageFont.truetype("arial.ttf", 26)
        for y in range(top, bottom + 1, spacing):
            draw.line((0, y, image.width - 1, y), fill="#737373", width=2)
        draw.line((97, 0, 97, image.height - 1), fill="#83450e", width=3)
        for x in (365, 707):
            draw.line((x, top, x, bottom), fill=ink, width=2)
        for left, right in ((230, 300), (550, 637)):
            draw.line((left, beam, right, beam), fill=ink, width=6)
        draw.line((282, beam - 11, 300, beam - 11), fill=ink, width=5)

        for x, string, fret in ((65, 3, 14), (135, 3, 12), (230, 2, 13), (300, 2, 15),
                                (420, 3, 14), (550, 3, 14), (637, 4, 10)):
            y = top + (string - 1) * spacing
            start = beam - spacing if x == 420 else y + 14
            draw.line((x, start, x, beam + 2), fill=ink, width=2)
            text = str(fret)
            left, upper, right, lower = draw.textbbox((0, 0), text, font=font)
            ox = round(x - (left + right) / 2)
            oy = round(y - (upper + lower) / 2)
            draw.rectangle((ox + left - 2, oy + upper - 1, ox + right + 2, oy + lower + 1), fill="#15171a")
            draw.text((ox, oy), text, fill=ink, font=font)
        for x, y in ((75, 236), (145, 236), (240, 223), (430, 236)):
            draw.ellipse((x - 3, y - 3, x + 2, y + 2), fill=ink)

        result = recognize(image)
        self.assertEqual(note_rows(result), (
            (((3, 14),), ((3, 12),), ((2, 13),), ((2, 15),)),
            (((3, 14),), ((3, 14),), ((4, 10),)),
        ))
        self.assertEqual([bar.durations for bar in result.measures], [(4, 4, 8, 16), (2, 8, 8)])
        self.assertEqual([bar.rhythm_marks.dotted_notes for bar in result.measures], [{0, 1, 2}, {0}])
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("已按截图边缘预览", result.warnings[0])

    def test_reads_complete_bars_over_an_uneven_video_background(self):
        backdrop = ImageOps.colorize(
            Image.linear_gradient("L").rotate(90).resize((680, 220)), "#101a20", "#ad687a",
        )
        image = backdrop.copy()
        draw = ImageDraw.Draw(image)
        top, spacing = 52, 20
        ink = "#e0e2e4"
        font = ImageFont.truetype("arial.ttf", 22)
        for y in range(top, top + 6 * spacing, spacing):
            draw.line((0, y, image.width - 1, y), fill="#808084", width=2)
        for x in (8, 275, 550):
            draw.line((x, top, x, top + 5 * spacing + 1), fill=ink, width=2)
        for x, string, fret in ((62, 2, 12), (118, 3, 13), (178, 2, 18), (230, 4, 17),
                                (325, 2, 13), (380, 3, 14), (437, 2, 18), (498, 4, 12),
                                (593, 2, 13), (637, 2, 14)):
            y = top + (string - 1) * spacing
            text = str(fret)
            left, upper, right, lower = draw.textbbox((0, 0), text, font=font)
            ox = round(x - (left + right) / 2)
            oy = round(y - (upper + lower) / 2)
            box = ox + left - 2, oy + upper - 1, ox + right + 2, oy + lower + 1
            image.paste(backdrop.crop(box), box[:2])
            draw.text((ox, oy), text, fill=ink, font=font)
            draw.line((x, box[3] + 2, x, 198), fill=ink, width=2)

        result = recognize(image)
        self.assertEqual(note_rows(result), (
            (((2, 12),), ((3, 13),), ((2, 18),), ((4, 17),)),
            (((2, 13),), ((3, 14),), ((2, 18),), ((4, 12),)),
        ))
        self.assertEqual([bar.durations for bar in result.measures], [(4, 4, 4, 4)] * 2)
        self.assertIn("有小节边界未完整截入，仅识别两侧竖线都可见的小节。", result.warnings)

    def test_reads_short_rests_between_frets_at_different_scales(self):
        backdrop = ImageOps.colorize(
            Image.linear_gradient("L").rotate(90).resize((675, 228)), "#141719", "#95665e",
        )
        image = backdrop.copy()
        draw = ImageDraw.Draw(image)
        top, spacing, bottom = 55, 22, 165
        ink = "#e2e4e6"
        frets = ImageFont.truetype("arial.ttf", 24)
        rests = ImageFont.truetype("seguisym.ttf", 62)
        for y in range(top, bottom + 1, spacing):
            draw.line((0, y, image.width - 1, y), fill="#858488", width=2)
        for x in (10, 662):
            draw.line((x, top, x, bottom + 1), fill=ink, width=2)

        def draw_symbol(x, y, text, font, padding=0):
            left, upper, right, lower = font.getbbox(text)
            ox, oy = round(x - (left + right) / 2), round(y - (upper + lower) / 2)
            box = ox + left - padding, oy + upper - padding, ox + right + padding, oy + lower + padding
            image.paste(backdrop.crop(box), box[:2])
            draw.text((ox, oy), text, fill=ink, font=font)
            return box[3]

        for x, string, fret in ((80, 2, 15), (256, 2, 15), (450, 3, 14), (565, 2, 13)):
            y = top + (string - 1) * spacing
            stem_top = draw_symbol(x, y, str(fret), frets, padding=2)
            draw.line((x, stem_top + 2, x, 207), fill=ink, width=2)
        for x in (164, 348):
            draw_symbol(x, top + 2 * spacing, "\U0001d140", rests)

        for scale in (0.8, 1.0, 1.25):
            with self.subTest(scale=scale):
                source = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
                result = recognize(source)
                self.assertEqual(note_rows(result), ((((2, 15),), ((2, 15),), ((3, 14),), ((2, 13),)),))
                self.assertEqual([(index, value) for index, value, _ in result.measures[0].rests], [(1, 32), (2, 32)])

    def test_requires_a_single_source_part_when_both_play(self):
        with self.assertRaises(ValueError):
            recognize(engraved_tab(second_part_has_notes=True))

    def test_still_reads_clean_tab_and_sequential_rows(self):
        first, second = sample_image(1), sample_image(2)
        stacked = Image.new("RGB", (max(first.width, second.width), first.height + second.height + 35), "white")
        stacked.paste(first, (0, 0))
        stacked.paste(second, (0, first.height + 35))
        result = recognize(stacked)
        self.assertEqual(note_rows(result), SAMPLE_NOTES[1] + SAMPLE_NOTES[2])
        self.assertTrue(all(measure.durations is None for measure in result.measures))
        self.assertEqual(result.warnings, [])


class Gp5DeadNoteTests(unittest.TestCase):
    def test_dead_note_survives_append_and_stays_distinct_from_open_string(self):
        with NamedTemporaryFile(suffix=".gp5", delete_on_close=False) as handle:
            guitarpro.write(Song(), handle, version=(5, 1, 0))
            handle.close()
            bars = parse_preview("1:0+2:X 2:12")
            self.assertEqual(append_measures(handle.name, bars), (2, 2))
            score = guitarpro.parse(handle.name)
        first, second = score.tracks[0].measures[1].voices[0].beats[:2]
        self.assertEqual([(n.string, n.type) for n in first.notes], [(1, NoteType.normal), (2, NoteType.dead)])
        self.assertEqual(first.notes[0].value, 0)
        self.assertEqual(second.notes[0].value, 12)


class Gp5TimingTests(unittest.TestCase):
    def test_mixed_durations_survive_append_and_require_a_complete_bar(self):
        with NamedTemporaryFile(suffix=".gp5", delete_on_close=False) as handle:
            guitarpro.write(Song(), handle, version=(5, 1, 0))
            handle.close()
            mixed = parse_preview("1:0/8 2:x/16 1:3/16 2:5/4 1:7/2")
            self.assertEqual(append_measures(handle.name, mixed), (2, 2))
            with self.assertRaisesRegex(ValueError, "时值合计"):
                append_measures(handle.name, parse_preview("1:8/16"))
            self.assertEqual(append_measures(handle.name, parse_preview("1:8/?", draft=True), 8), (3, 3))
            score = guitarpro.parse(handle.name)
        rhythm = score.tracks[0].measures[1].voices[0].beats
        self.assertEqual([beat.duration.value for beat in rhythm], [8, 16, 16, 4, 2])
        self.assertEqual(sum(beat.duration.time for beat in rhythm), score.measureHeaders[1].length)
        self.assertEqual(rhythm[1].notes[0].type, NoteType.dead)
        draft = score.tracks[0].measures[2].voices[0].beats
        self.assertEqual(draft[0].duration.value, 8)
        self.assertTrue(all(not beat.notes for beat in draft[1:]))

    def test_dotted_values_and_triplets_keep_onsets_and_brackets(self):
        with NamedTemporaryFile(suffix=".gp5", delete_on_close=False) as handle:
            guitarpro.write(Song(), handle, version=(5, 1, 0))
            handle.close()
            self.assertEqual(append_measures(handle.name, parse_preview(
                "2:8/8. -/16 1:12/8t3 1:14/8t3 1:15/8t3 2:12/2")), (2, 2))
            self.assertEqual(append_measures(handle.name, parse_preview(
                "2:8/4t3b -/4t3b 2:10/4t3b -/8. -/16 2:12/4")), (3, 3))
            score = guitarpro.parse(handle.name)
        earlier, later = (measure.voices[0].beats for measure in score.tracks[0].measures[1:])
        self.assertEqual([beat.duration.time for beat in earlier], [720, 240, 320, 320, 320, 1920])
        self.assertEqual([beat.startInMeasure for beat in later], [0, 640, 1280, 1920, 2640, 2880])
        self.assertTrue(earlier[0].duration.isDotted)
        self.assertEqual(later[1].status, BeatStatus.rest)
        self.assertEqual(later[3].status, BeatStatus.rest)
        self.assertTrue(later[3].duration.isDotted)
        self.assertEqual([beat.display.tupletBracket for beat in later[:3]],
                         [TupletBracket.start, TupletBracket.none, TupletBracket.end])
        self.assertTrue(all(beat.display.forceBracket for beat in later[:3]))
        self.assertTrue(all(not beat.display.forceBracket for beat in earlier[2:5]))

    def test_incomplete_triplet_requires_correction(self):
        with self.assertRaisesRegex(ValueError, "三连音缺少组员"):
            parse_preview("2:10/8t3 -/8t3 2:12/8")
        with self.assertRaisesRegex(ValueError, "三连音缺少组员"):
            parse_preview("2:10/8t3 -/8t3b 2:12/8t3")

    def test_uncertain_duration_requires_correction_or_draft(self):
        with self.assertRaisesRegex(ValueError, "缺少有效时值"):
            parse_preview("2:x/?")
        self.assertEqual(parse_preview("2:x/?", draft=True), [(((2, "x"),),)])


class TappingTests(unittest.TestCase):
    def test_detects_circled_t_and_keeps_frets_and_beams(self):
        staff = engraved_tab()
        image = Image.new("RGB", (staff.width, staff.height + 70), "white")
        image.paste(staff, (0, 70))
        draw = ImageDraw.Draw(image)
        for x in (407, 565, 690):
            draw.ellipse((x - 14, 53, x + 14, 81), outline="black", width=3)
        for x in (407, 690):
            draw.line((x - 6, 61, x + 6, 61), fill="black", width=2)
            draw.line((x, 61, x, 75), fill="black", width=2)
        draw.line((560, 61, 570, 61, 563, 74), fill="black", width=2)  # Circled 7.
        draw.line((209, 61, 221, 61), fill="black", width=2)
        draw.line((215, 61, 215, 75), fill="black", width=2)  # Bare T.

        result = recognize(image)
        self.assertEqual(set(find_tapping(image, result.measures)), {(0, 2), (1, 1)})
        self.assertEqual(note_rows(result), (FIRST_BAR, SECOND_BAR))
        self.assertEqual([bar.durations for bar in result.measures], [(8, 16, 16), (16, 8, 16)])

    def test_unmarked_samples_have_no_tapping(self):
        for index in (1, 2):
            image = sample_image(index)
            self.assertEqual(find_tapping(image, recognize(image).measures), {})

    def test_appends_native_tapping_with_source_and_draft_durations(self):
        with NamedTemporaryFile(suffix=".gp5", delete_on_close=False) as handle:
            guitarpro.write(Song(), handle, version=(5, 1, 0))
            handle.close()
            timed = parse_preview("2:7/8 2:9/8[T] 2:x/4 1:11/2")
            self.assertEqual(append_measures(handle.name, timed), (2, 2))
            draft = parse_preview("2:12/?[T] 1:0/8", draft=True)
            self.assertEqual(append_measures(handle.name, draft, 8), (3, 3))
            song = guitarpro.parse(handle.name)
        beats = song.tracks[0].measures[1].voices[0].beats
        self.assertEqual([beat.duration.value for beat in beats], [8, 8, 4, 2])
        self.assertEqual([beat.effect.slapEffect for beat in beats],
                         [SlapEffect.none, SlapEffect.tapping, SlapEffect.none, SlapEffect.none])
        self.assertEqual(beats[2].notes[0].type, NoteType.dead)
        draft_first = song.tracks[0].measures[2].voices[0].beats[0]
        self.assertEqual(draft_first.duration.value, 8)
        self.assertEqual(draft_first.effect.slapEffect, SlapEffect.tapping)


class EngravedEffectsTests(unittest.TestCase):
    def test_reads_both_bends_in_the_light_reference(self):
        from engraved_effects import find_engraved_techniques

        image_path = Path(__file__).resolve().parents[1] / "examples" / "recognition-suite" / "02-effects-and-rests.png"
        with Image.open(image_path) as image:
            effects = find_engraved_techniques(image, recognize(image).measures)
        bends = {(effect.column, effect.string, effect.code) for effect in effects if effect.code.startswith("B")}
        self.assertEqual(bends, {((1, 1), 2, "B1R"), ((2, 1), 2, "B2")})

    def test_round_trip_legato_bends_vibrato_tie_and_internal_rest(self):
        with NamedTemporaryFile(suffix=".gp5", delete_on_close=False) as handle:
            guitarpro.write(Song(), handle, version=(5, 1, 0))
            handle.close()
            bars = parse_preview("2:10[H]/4[T] 2:12[P]/4 2:10[B1R]/4 2:10[V]/4\n"
                                 "2:10[Tie]/8 2:13[B2][V]/2 -/4 2:13/8")
            self.assertEqual(append_measures(handle.name, bars), (2, 3))
            score = guitarpro.parse(handle.name)
        earlier, later = score.tracks[0].measures[1:]
        previous = earlier.voices[0].beats
        self.assertEqual(previous[0].effect.slapEffect, SlapEffect.tapping)
        self.assertTrue(previous[0].notes[0].effect.hammer)
        self.assertTrue(previous[1].notes[0].effect.hammer)
        released = previous[2].notes[0].effect.bend
        self.assertEqual(released.type, BendType.bendRelease)
        self.assertEqual(released.value, 50)
        self.assertEqual([point.value for point in released.points], [0, 2, 0])
        self.assertTrue(previous[3].notes[0].effect.vibrato)
        tied, bent, rest, after_rest = later.voices[0].beats
        self.assertEqual((tied.notes[0].type, tied.notes[0].value), (NoteType.tie, 10))
        full_bend = bent.notes[0].effect.bend
        self.assertEqual(full_bend.type, BendType.bend)
        self.assertEqual(full_bend.value, 100)
        self.assertEqual([point.value for point in full_bend.points], [0, 4])
        self.assertTrue(bent.notes[0].effect.vibrato)
        self.assertEqual((rest.status, rest.duration.value, rest.notes), (BeatStatus.rest, 4, []))
        self.assertEqual(after_rest.start - later.start, 3360)

    def test_round_trip_prebend_and_prebend_release(self):
        with NamedTemporaryFile(suffix=".gp5", delete_on_close=False) as handle:
            guitarpro.write(Song(), handle, version=(5, 1, 0))
            handle.close()
            bars = parse_preview("2:20[B2P]/2 2:20[B2PR]/2")
            self.assertEqual(append_measures(handle.name, bars), (2, 2))
            score = guitarpro.parse(handle.name)
        held, released = [beat.notes[0].effect.bend for beat in score.tracks[0].measures[1].voices[0].beats]
        self.assertEqual((held.type, held.value, [point.value for point in held.points]), (BendType.prebend, 100, [4, 4]))
        self.assertEqual((released.type, released.value, [point.value for point in released.points]),
                         (BendType.prebendRelease, 100, [4, 0]))

    def test_invalid_connections_leave_the_existing_score_unchanged(self):
        with NamedTemporaryFile(suffix=".gp5", delete_on_close=False) as handle:
            guitarpro.write(Song(), handle, version=(5, 1, 0))
            handle.close()
            path = Path(handle.name)
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "击弦或勾弦"):
                append_measures(path, parse_preview("2:10[H]/1\n-\n2:12/1"))
            with self.assertRaisesRegex(ValueError, "延音缺少"):
                append_measures(path, parse_preview("2:10[Tie]/1"))
            self.assertEqual(path.read_bytes(), before)


class SlideTests(unittest.TestCase):
    @staticmethod
    def compact_tab(*, slides: bool):
        background = "#f5f5f5"
        image = Image.new("RGB", (460, 151), background)
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype("arial.ttf", 20)
        top, spacing = 42, 17
        for y in range(top, top + 6 * spacing, spacing):
            draw.line((0, y, image.width - 1, y), fill="#8a8a8a")
        for x in (9, 450):
            draw.line((x, top, x, top + 5 * spacing), fill="black", width=2)
        frets = ((47, 3, 7), (93, 3, 5), (133, 3, 4), (161, 3, 5), (190, 3, 4),
                 (226, 4, 5), (256, 4, 7), (336, 3, 12), (374, 3, 10), (413, 3, 9))
        edges = {}
        for x, string, fret in frets:
            y = top + (string - 1) * spacing
            text = str(fret)
            a, b, c, d = font.getbbox(text)
            ox, oy = round(x - (a + c) / 2), round(y - (b + d - 1) / 2)
            draw.rectangle((ox + a - 1, oy + b - 1, ox + c, oy + d), fill=background)
            draw.text((ox, oy), text, font=font, fill="black")
            edges[x] = (ox + a, ox + c, y)
        draw.arc((133, 57, 190, 75), 180, 360, fill="black", width=2)
        draw.arc((336, 54, 413, 75), 180, 360, fill="black", width=2)
        if slides:
            for start, end, rise in ((226, 256, 5), (336, 374, -5), (374, 413, -5)):
                left, y = edges[start][1:]
                draw.line((left, y + rise, edges[end][0] - 1, y - rise), fill="black", width=2)
        return image

    def test_reads_slides_and_recovers_merged_frets_without_stems(self):
        source = self.compact_tab(slides=True)
        for image in (source, ImageOps.invert(source)):
            with self.subTest(background=image.getpixel((0, 0))):
                original = recognize(image)
                self.assertIn(((4, None),), note_rows(original)[0])
                result = recognize(image, detect_slides=True)
                self.assertEqual(note_rows(result), (
                    (((3, 7),), ((3, 5),), ((3, 4),), ((3, 5),), ((3, 4),),
                     ((4, 5),), ((4, 7),), ((3, 12),), ((3, 10),), ((3, 9),)),
                ))
                self.assertIsNone(result.measures[0].durations)
                effects = find_engraved_techniques(image, result.measures)
                self.assertEqual({(mark.column, mark.string, mark.code) for mark in effects}, {
                    ((0, 5), 4, "S"), ((0, 7), 3, "SL"), ((0, 8), 3, "SL"),
                })

    def test_slurs_without_diagonals_do_not_change_recognition(self):
        image = self.compact_tab(slides=False)
        result = recognize(image, detect_slides=True)
        self.assertEqual(result, recognize(image))
        self.assertEqual(find_engraved_techniques(image, result.measures), [])

    def test_round_trips_native_slides_on_source_notes(self):
        with NamedTemporaryFile(suffix=".gp5", delete_on_close=False) as handle:
            guitarpro.write(Song(), handle, version=(5, 1, 0))
            handle.close()
            bars = parse_preview("2:8+3:5[S]/4 3:7[SL]/4 3:9/4 3:8[SL]/4\n3:5/1")
            self.assertEqual(append_measures(handle.name, bars), (2, 3))
            self.assertEqual(append_measures(handle.name, parse_preview("2:9/1")), (4, 4))
            song = guitarpro.parse(handle.name)
        first, second = song.tracks[0].measures[1:3]
        beats = first.voices[0].beats
        self.assertEqual([(n.string, n.value, n.effect.slides) for n in beats[0].notes], [
            (2, 8, []), (3, 5, [SlideType.shiftSlideTo]),
        ])
        self.assertEqual([beat.notes[0].effect.slides for beat in beats[1:]], [
            [SlideType.legatoSlideTo], [], [SlideType.legatoSlideTo],
        ])
        self.assertEqual(second.voices[0].beats[0].notes[0].effect.slides, [])

    def test_invalid_slide_links_leave_the_score_intact(self):
        with NamedTemporaryFile(suffix=".gp5", delete_on_close=False) as handle:
            guitarpro.write(Song(), handle, version=(5, 1, 0))
            handle.close()
            target = Path(handle.name)
            saved = target.read_bytes()
            for preview in ("3:5[S]/2 3:5/2", "3:5[SL]/2 4:7/2", "3:5[S]/4 -/4 3:7/2",
                            "3:5[S]/1", "3:5[S][SL]/2 3:7/2", "3:5[H][SL]/2 3:7/2", "3:5[S]\n3:7"):
                with self.subTest(preview=preview):
                    with self.assertRaisesRegex(ValueError, "滑弦|冲突的技法"):
                        append_measures(target, parse_preview(preview))
                    self.assertEqual(target.read_bytes(), saved)


if __name__ == "__main__":
    unittest.main()
