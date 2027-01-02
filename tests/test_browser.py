import json
from pathlib import Path
import shutil
import subprocess
import unittest

from browser.adapter import browser_score, render
from soramimic_score import loads


class BrowserTests(unittest.TestCase):
    rows = [[0, 0.4, 57, 0.95], [0.6, 1, 69, 0.95]]

    def test_local_exports(self):
        files = render(json.dumps(self.rows), "きゃん\nそら")
        score = loads(files["json"]).score
        self.assertEqual([(s.kana, s.midi_pitch) for s in score.synthesis_plan],
                         [("キャン", 57), ("ソ", 57), ("ラ", 69)])
        self.assertIn("そら", files["srt"].decode())
        self.assertTrue(files["mid"].startswith(b"MThd"))

    def test_extra_syllables_use_long_notes_before_short_attacks(self):
        rows = [[0, 0.1, 57, 0.9], [0.2, 1.1, 60, 0.9]]
        slots = browser_score(rows, "あいうえ").score.synthesis_plan
        self.assertEqual([s.midi_pitch for s in slots], [57, 60, 60, 60])
        self.assertEqual([round(s.start_sec, 2) for s in slots], [0, 0.2, 0.5, 0.8])
        self.assertAlmostEqual(slots[-1].end_sec, 1.1)

    def test_placeholder_and_continuation(self):
        document = browser_score(self.rows, "")
        self.assertEqual(document.score.canonical_text, "ララ")
        self.assertIn("placeholder", {e.source for e in document.observations.evidence})
        slots = browser_score(self.rows, "は").score.synthesis_plan
        self.assertEqual([(s.start_sec, s.continuation) for s in slots],
                         [(0, False), (0.6, True)])

    def test_recognized_lines_use_asr_boundaries_and_keep_spelling(self):
        rows = [[0, 0.3, 57, 0.9], [0.4, 0.9, 60, 0.9], [1, 1.5, 62, 0.9]]
        recognized = [
            {"text": "空", "kana": "ソラ", "timestamp": [0, 0.4]},
            {"text": "日", "kana": "ヒ", "timestamp": [0.4, 1.5]},
        ]
        files = render(json.dumps(rows), "", json.dumps(recognized), True)
        document = loads(files["json"])
        self.assertEqual(document.score.canonical_text, "空\n日")
        self.assertEqual([s.midi_pitch for s in document.score.synthesis_plan], [57, 57, 60, 62])
        self.assertIn("[00:00.40]日", files["lrc"].decode())
        self.assertTrue(all("scnet" in n.sources for n in document.observations.note_candidates))
        self.assertEqual(document.observations.evidence[-1].detail["segments"], recognized)

    def test_manual_kana_takes_priority_over_recognition(self):
        recognized = [{"text": "日", "kana": "ヒ", "timestamp": [0, None]}]
        doc = browser_score(self.rows, "あお", recognized)
        self.assertEqual(doc.score.canonical_text, "あお")
        self.assertNotIn("segments", doc.observations.evidence[-1].detail)
        self.assertNotIn("scnet", doc.observations.note_candidates[0].sources)

    def test_binary_presence_is_not_a_pitch_probability(self):
        files = render(json.dumps([[0, 0.3, 57, 1]]), "", detector="browser-game")
        slot = loads(files["json"]).score.synthesis_plan[0]
        self.assertIsNone(slot.pitch_confidence)
        self.assertIn("browser-game", slot.pitch_sources)
        swift = browser_score(self.rows, "", detector="browser-swiftf0")
        self.assertEqual(swift.score.synthesis_plan[0].pitch_confidence, .95)

    def test_game_pulse_preserves_shared_edges_rests_and_short_attacks(self):
        starts = [i * .5 for i in range(60)]
        starts[11] += .03
        rows = [[t, starts[i + 1] if i + 1 < len(starts) else t + .4, 60, 1]
                for i, t in enumerate(starts)]
        rows[20][1] -= .12
        rows[35][1] = starts[35] + .04
        lines = [{"text": "あ", "kana": "ア", "timestamp": [0, 30]}]
        doc = browser_score(rows, "", lines, detector="browser-game", kana_times=[0])
        notes = doc.score.synthesis_plan
        self.assertEqual(len(notes), len(rows))
        self.assertTrue(5.5 < notes[11].start_sec < starts[11])
        self.assertEqual(notes[10].end_sec, notes[11].start_sec)
        self.assertLess(notes[20].end_sec, notes[21].start_sec)
        self.assertEqual(notes[35].end_sec, rows[35][1])
        self.assertTrue(all(a.end_sec <= b.start_sec for a, b in zip(notes, notes[1:])))
        self.assertIn("pulses_per_minute", doc.observations.evidence[0].detail)
        manual = browser_score(rows, "あ", detector="browser-game")
        self.assertEqual(manual.score.synthesis_plan[11].start_sec, starts[11])

    def test_irregular_game_attacks_keep_original_timing(self):
        from random import Random
        rng = Random(31)
        starts = [i * .5 + rng.random() * .35 for i in range(100)]
        rows = [[t, t + .12, 60, 1] for t in starts]
        lines = [{"text": "あ", "kana": "ア", "timestamp": [0, 50]}]
        doc = browser_score(rows, "", lines, detector="browser-game", kana_times=[0])
        self.assertEqual([s.start_sec for s in doc.score.synthesis_plan], starts)
        self.assertNotIn("pulses_per_minute", doc.observations.evidence[0].detail)

    def test_character_times_anchor_syllables_and_keep_intervening_notes(self):
        rows = [[i, i + .5, 60 + i, .9] for i in range(4)]
        lines = [{"text": "きゃく", "kana": "キャク", "timestamp": [0, 4]}]
        doc = browser_score(rows, "", lines, kana_times=[0, .05, 2.86])
        self.assertEqual([s.kana for s in doc.score.synthesis_plan], ["キャ", "ー", "ー", "ク"])
        self.assertEqual(doc.observations.evidence[-1].kind, "reazon-kana-ctc")
        manual = browser_score(rows, "きゃく", lines, kana_times=[0, .05, 2.86])
        self.assertEqual([s.kana for s in manual.score.synthesis_plan], ["キャ", "ー", "ク", "ー"])
        self.assertNotIn("kana_start_sec", manual.observations.evidence[-1].detail)

    def test_written_vowel_needs_a_separate_timed_note(self):
        rows = [[0, .3, 61, 1], [.3, .6, 62, 1], [.6, 1, 64, 1]]
        lines = [{"text": "あ", "kana": "ア"},
                 {"text": "今日", "kana": "キョー", "writtenKana": "キョウ"}]

        def plan(time, lyrics="", notes=rows):
            doc = browser_score(notes, lyrics, lines, detector="browser-game",
                                kana_times=[0, .24, .3, time])
            return doc.score.synthesis_plan

        slots = plan(.54)
        self.assertEqual([(s.kana, s.start_sec, s.end_sec, s.midi_pitch) for s in slots],
                         [("ア", 0, .3, 61), ("キョ", .3, .6, 62), ("ウ", .6, 1, 64)])
        self.assertEqual([s.kana for s in plan(.31)], ["ア", "キョー", "ー"])
        self.assertEqual([s.kana for s in plan(.54, notes=rows[:2])], ["ア", "キョー"])
        self.assertEqual([s.kana for s in plan(.54, "あきょー")], ["ア", "ー", "キョー"])

    def test_game_assigns_early_syllable_to_next_attack_across_rest(self):
        rows = [[0, .3, 60, 1], [.6, 1, 62, 1]]
        lines = [{"text": "あい", "kana": "アイ", "timestamp": [0, 1]}]
        doc = browser_score(rows, "", lines, detector="browser-game", kana_times=[0, .4])
        self.assertEqual([(s.kana, s.start_sec, s.end_sec) for s in doc.score.synthesis_plan],
                         [("ア", 0, .3), ("イ", .6, 1)])

    def test_game_keeps_late_syllable_on_sustain_and_reserves_next_attack(self):
        rows = [[0, .8, 60, 1], [.8, 1, 62, 1]]
        lines = [{"text": "あいう", "kana": "アイウ", "timestamp": [0, 1]}]
        doc = browser_score(rows, "", lines, detector="browser-game", kana_times=[0, .65, .74])
        self.assertEqual([(s.kana, s.midi_pitch) for s in doc.score.synthesis_plan],
                         [("ア", 60), ("イ", 60), ("ウ", 62)])
        self.assertAlmostEqual(doc.score.synthesis_plan[1].start_sec, .71)

    def test_recheck_only_split_game_notes_with_separated_voice_and_timing(self):
        rows = [[0, .8, 60, 1], [.8, 1, 62, 1]]
        lines = [{"text": "あいう", "kana": "アイウ", "timestamp": [0, 1]}]
        calls = []

        def estimate(start, end, pitch):
            calls.append((start, end, pitch))
            return pitch if start == 0 else pitch + 2

        def make(separated=True, times=(0, .65, .74), lyrics=""):
            return browser_score(rows, lyrics, lines, separated, "browser-game", times,
                                 split_pitch=estimate).score.synthesis_plan

        make(False)
        make(times=None)
        make(lyrics="あいう")
        self.assertEqual(calls, [])
        slots = make()
        self.assertEqual(len(calls), 2)
        self.assertAlmostEqual(calls[1][0], .71)
        self.assertEqual([s.midi_pitch for s in slots], [60, 62, 62])
        self.assertEqual(["vocal-autocorrelation" in s.pitch_sources for s in slots],
                         [False, True, False])

    def test_ctc_preserves_unequal_syllable_durations_within_a_pitch(self):
        lines = [{"text": "きゃく", "kana": "キャク", "timestamp": [0, 1]}]
        rows = [[0, 1, 63, .9]]
        doc = browser_score(rows, "", lines, kana_times=[0, .05, .7])
        first, last = doc.score.synthesis_plan
        self.assertEqual([first.kana, last.kana], ["キャ", "ク"])
        self.assertAlmostEqual(first.end_sec, .76)
        self.assertEqual(first.end_sec, last.start_sec)
        self.assertEqual((first.start_sec, last.end_sec), (0, 1))
        self.assertEqual(browser_score(rows, "きゃく").score.synthesis_plan[0].end_sec, .5)

    def test_ctc_never_splits_outside_a_short_note(self):
        lines = [{"text": "あいう", "kana": "アイウ", "timestamp": [0, 2]}]
        for times in ([0, 0, 0], [1, 1, 1]):
            doc = browser_score([[.3, .39, 62, 1]], "", lines, kana_times=times)
            slots = doc.score.synthesis_plan
            self.assertEqual([(round(s.start_sec, 2), round(s.end_sec, 2)) for s in slots],
                             [(.3, .33), (.33, .36), (.36, .39)])

    def test_small_recognizer_keeps_timing_and_manual_provenance_separate(self):
        lines = json.dumps([{"text": "あい", "kana": "アイ", "timestamp": [0, 1]}])
        for model, kana, source in [
            ("small", "", "whisper-small-kuromoji"),
            ("hybrid", "", "whisper-small-chibi-asr-v2-kuromoji"),
            ("small", "あい", "supplied-kana"),
            ("hybrid", "あい", "supplied-kana"),
        ]:
            files = render(json.dumps(self.rows), kana, lines, times_json="[0, 0.6]", asr=model)
            evidence = loads(files["json"]).observations.evidence[-1]
            self.assertEqual(evidence.source, source)
            self.assertEqual("kana_start_sec" in evidence.detail, not kana)
            self.assertEqual("segments" in evidence.detail, not kana)

    def test_chibi_windows_keep_absolute_time_and_source(self):
        lines = [{"text": "あ", "kana": "ア", "timestamp": [0, 30]},
                 {"text": "い", "kana": "イ", "timestamp": [60, 65]}]
        rows = [[0, 1, 57, .9], [10, 11, 58, .9], [62, 63, 59, .9]]
        doc = browser_score(rows, "", lines, asr="chibi")
        self.assertEqual(doc.observations.evidence[-1].source, "chibi-asr-v2-kuromoji")
        self.assertEqual([s.kana for s in doc.score.synthesis_plan], ["ア", "ー", "イ"])

    def test_simultaneous_syllables_do_not_drop_leading_notes(self):
        lines = [{"text": "あい", "kana": "アイ", "timestamp": [0, 1]}]
        doc = browser_score(self.rows, "", lines, kana_times=[.6, .7])
        self.assertEqual([s.midi_pitch for s in doc.score.synthesis_plan], [57, 69, 69])
        self.assertEqual(doc.score.canonical_text, "あい")

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            browser_score([], "")
        with self.assertRaises(ValueError):
            browser_score(self.rows, "漢字")

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_pitch_and_silence(self):
        script = Path(__file__).resolve().parents[1] / "browser" / "pitch.js"
        result = subprocess.check_output(["node", "-e", script.read_text() + """
            const samples = new Float32Array(12000);
            const silent = detectNotes(samples);
            for (let i = 0; i < 4000; i++) {
                samples[i] = Math.sin(2 * Math.PI * 220 * i / 8000);
                samples[i+8000] = Math.sin(2 * Math.PI * 440 * i / 8000);
            }
            console.log(JSON.stringify([silent, detectNotes(samples)]));
        """])
        silent, notes = json.loads(result)
        self.assertEqual(silent, [])
        self.assertEqual([n[2] for n in notes], [57, 69])
        self.assertAlmostEqual(notes[0][1], 0.5, delta=0.03)
        self.assertAlmostEqual(notes[1][0], 1, delta=0.03)

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_vibrato_and_sustained_semitone_change(self):
        script = Path(__file__).resolve().parents[1] / "browser" / "pitch.js"
        notes = json.loads(subprocess.check_output(["node", "-e", script.read_text() + """
            const samples = new Float32Array(16000);
            let phase = 0;
            for (let i = 0; i < samples.length; i++) {
                const offset = (i >= 8000 ? 1 : 0) + 0.7 * Math.sin(2 * Math.PI * 6 * i / 8000);
                phase += 2 * Math.PI * 220 * 2 ** (offset / 12) / 8000;
                samples[i] = Math.sin(phase);
            }
            console.log(JSON.stringify(detectNotes(samples)));
        """]))
        self.assertEqual([n[2] for n in notes], [57, 58])
        self.assertAlmostEqual(notes[0][1], 1, delta=0.04)
        self.assertEqual(notes[0][1], notes[1][0])

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_inference_windows_and_note_boundaries(self):
        subprocess.run(["node", Path(__file__).with_name("browser_inference.mjs")], check=True)

    def test_pitch_detector_provenance(self):
        files = render(json.dumps(self.rows), "", "[]", True, "browser-swiftf0")
        observations = loads(files["json"]).observations
        self.assertEqual(observations.evidence[0].source, "browser-swiftf0")
        self.assertEqual(observations.note_candidates[0].sources, ("scnet", "browser-swiftf0"))
