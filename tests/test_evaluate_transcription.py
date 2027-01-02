import unittest

from scripts.evaluate_transcription import evaluate, matches, rates, time_shift


def note(start, pitch=60, kana="ト", length=.25):
    return dict(start_sec=start, end_sec=start + length, midi_pitch=pitch, kana=kana)


def side(*notes, text="ト", kana="ト"):
    return dict(notes=list(notes), text=text, kana=kana)


class TestTranscriptionMetrics(unittest.TestCase):
    def test_shift_is_onset_only_and_diagnostic_delta_is_never_applied(self):
        ref = side(note(0, 74), note(1, 74))
        pred = side(note(2), note(3))
        counts, shift, mode = evaluate(ref, pred, 1)
        self.assertAlmostEqual(shift, 1.96)
        self.assertEqual(mode, 14)
        self.assertEqual(counts["note"], 0)
        self.assertEqual(counts["raw"], 0)

    def test_octave_diagnostics_keep_the_same_time_shift_and_matching_rules(self):
        ref = side(note(0), note(1, 72), note(2, 84), note(3, 74))
        pred = side(note(2), note(3), note(4), note(4), note(5))
        counts, _, _ = evaluate(ref, pred, 1)
        self.assertEqual(counts["raw"], 0)
        self.assertEqual(counts["aligned"], 1)
        self.assertEqual(counts["note"], 1)
        self.assertEqual(counts["pitch_class"], 3)
        self.assertEqual(rates(counts)["pitch_class_f1"], 6 / 9)

    def test_duplicates_and_augmented_paths(self):
        self.assertEqual(matches({0: [0, 1], 1: [0]}), 2)
        counts, _, _ = evaluate(side(note(0)), side(note(0), note(0)), 0)
        self.assertEqual(counts["raw"], 1)
        self.assertEqual(rates(counts)["note_f1"], 2 / 3)

    def test_joint_reading_and_duration_are_independent(self):
        ref = side(note(0, 72), note(1, 72), text="ト。")
        pred = side(note(0, kana="トオ", length=.36), note(1, kana="カ"), kana="トー")
        counts, _, _ = evaluate(ref, pred, 1)
        self.assertEqual(counts["note"], 2)
        self.assertEqual(counts["offset"], 1)
        self.assertEqual(counts["joint"], 1)
        self.assertEqual(counts["raw"], 0)
        self.assertEqual(counts["text_edits"], 0)
        self.assertEqual(counts["kana_edits"], 0)

    def test_failed_song_stays_in_denominator(self):
        counts, shift, mode = evaluate(side(note(1)), side(text="", kana=""), 0)
        self.assertEqual(shift, 0)
        self.assertIsNone(mode)
        self.assertEqual(rates(counts)["joint_f1"], 0)
        self.assertEqual(rates(counts)["text_error"], 1)

    def test_shift_counts_each_reference_once(self):
        self.assertEqual(time_shift([note(0), note(1)], [note(0), note(1)] + [note(5)] * 8), 0)
