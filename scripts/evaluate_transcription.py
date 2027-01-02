"""Score private transcription pairs locally. Run with python -m scripts.evaluate_transcription pairs.json.

The input is a list of objects with reference and prediction fields. Each side
contains text, kana and notes (start_sec, end_sec, midi_pitch, kana). Supply
one global --octaves value for the whole run. For comparison, aligned_f1 corrects
only timing and pitch_class_f1 ignores all octave differences after time alignment.
Neither diagnostic changes the main metrics.
"""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import json
import math
from pathlib import Path
import unicodedata

from soramimic_score.japanese import SPECIAL_MORAS, kana_to_moras, mora_vowel, phonemes_for_mora


def time_shift(reference, prediction):
    """Count each reference onset once per candidate shift, regardless of pitch."""
    # Union overlapping 50 ms windows before counting shifts on a 20 ms grid.
    windows = []
    for note in prediction:
        t = note["start_sec"]
        if windows and windows[-1][1] >= t - .05:
            windows[-1][1] = t + .05
        else:
            windows.append([t - .05, t + .05])
    left = [a for a, _ in windows]
    right = [b for _, b in windows]
    events = [0] * 3002
    for note in reference:
        t = note["start_sec"]
        for i in range(bisect_left(right, t - 30), bisect_right(left, t + 30)):
            a, b = windows[i]
            events[max(0, math.ceil((a - t) * 50 - 1e-8) + 1500)] += 1
            events[min(3001, math.floor((b - t) * 50 + 1e-8) + 1501)] -= 1
    best = (-1, 0, 0)
    count = 0
    for i in range(-1500, 1501):
        count += events[i + 1500]
        best = max(best, (count, -abs(i), -i))
    return -best[2] / 50


def reading_keys(notes):
    previous = None
    for note in notes:
        phones = []
        for mora in kana_to_moras(note["kana"]) if note["kana"] else ():
            sounds = phonemes_for_mora(mora, previous)
            vowel = mora_vowel(mora, previous)
            if vowel and vowel in "aiueo":
                previous = vowel
            if mora not in SPECIAL_MORAS:
                for sound in sounds:
                    if sound in "aiueo" and phones and phones[-1] == sound:
                        continue
                    phones.append(sound)
        yield tuple(phones) if note["kana"] else None


def matches(edges):
    """Maximum one-to-one matching, including ambiguous simultaneous onsets."""
    owner = {}

    def assign(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or assign(owner[j], seen):
                owner[j] = i
                return True
        return False

    return sum(assign(i, set()) for i in edges)


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def surface(s):
    return ''.join(c for c in unicodedata.normalize('NFKC', s).casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith('P'))


def reading(s):
    return [m for m in kana_to_moras(s) if m not in SPECIAL_MORAS] if s else []


F1_FIELDS = ("note", "offset", "joint", "raw", "aligned", "pitch_class")


def evaluate(reference, prediction, octaves):
    ref, pred = (sorted(side["notes"], key=lambda n: n["start_sec"])
                 for side in (reference, prediction))
    if not ref:
        raise ValueError("Missing reference notes")
    for n in ref + pred:
        if not all(math.isfinite(n[f]) for f in ("start_sec", "end_sec", "midi_pitch")) or n["end_sec"] <= n["start_sec"]:
            raise ValueError("Invalid note")
    shift = time_shift(ref, pred)
    keys = list(reading_keys(pred))
    starts = [p["start_sec"] for p in pred]
    edges = {f: {} for f in F1_FIELDS}
    differences = Counter()
    for i, (r, key) in enumerate(zip(ref, reading_keys(ref))):
        for raw in (False, True):
            start = r["start_sec"] + (0 if raw else shift)
            for j in range(bisect_left(starts, start - .05000001), bisect_right(starts, start + .05000001)):
                p = pred[j]
                delta = r["midi_pitch"] - p["midi_pitch"]
                if raw:
                    if abs(delta) <= .5:
                        edges["raw"].setdefault(i, []).append(j)
                    continue
                differences[round(delta)] += 1
                if abs(delta) <= .5:
                    edges["aligned"].setdefault(i, []).append(j)
                if abs(math.remainder(delta, 12)) <= .5:
                    edges["pitch_class"].setdefault(i, []).append(j)
                if abs(delta - 12 * octaves) > .5:
                    continue
                edges["note"].setdefault(i, []).append(j)
                tolerance = max(.05, .2 * (r["end_sec"] - r["start_sec"]))
                if abs(r["end_sec"] + shift - p["end_sec"]) <= tolerance + 1e-8:
                    edges["offset"].setdefault(i, []).append(j)
                if key is not None and key == keys[j]:
                    edges["joint"].setdefault(i, []).append(j)
    counts = Counter(reference=len(ref), predicted=len(pred))
    counts.update({field: matches(graph) for field, graph in edges.items()})
    for field, convert in (("text", surface), ("kana", reading)):
        target = convert(reference[field])
        counts[field] = len(target)
        counts[field + "_edits"] = distance(target, convert(prediction[field]))
    mode = differences.most_common(1)
    return counts, shift, mode[0][0] if mode else None


def rates(counts):
    result = {f + "_f1": 2 * counts[f] / (counts["reference"] + counts["predicted"])
              for f in F1_FIELDS}
    for field in ("text", "kana"):
        result[field + "_error"] = counts[field + "_edits"] / counts[field] if counts[field] else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("--octaves", type=int, default=0)
    args = parser.parse_args()
    total = Counter()
    tracks = []
    for pair in json.loads(args.pairs.read_text(encoding="utf-8")):
        counts, shift, mode = evaluate(pair["reference"], pair["prediction"], args.octaves)
        tracks.append(dict(counts=counts, shift_sec=shift, modal_pitch_delta=mode, **rates(counts)))
        total.update(counts)
    if not tracks:
        parser.error("At least one pair is required")
    print(json.dumps(dict(octaves=args.octaves, tracks=tracks, counts=total, **rates(total)), indent=2))


if __name__ == "__main__":
    main()
