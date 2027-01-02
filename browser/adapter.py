"""Compile browser pitch observations with supplied or recognized Japanese lyrics."""

from bisect import bisect_left, bisect_right
from cmath import exp, phase
from dataclasses import replace
from math import sin, tau
import heapq
import json

from soramimic_score.alignment import ObservedSingingUnit, build_known_lyrics_document
from soramimic_score.document import from_linked_observations
from soramimic_score.exports import EXPORTS
from soramimic_score.ir import Boundary, Evidence, Link, LinkCost, NoteCandidate
from soramimic_score.japanese import (LyricSpan, ReadingCandidate, kana_to_moras,
                                     kana_to_syllables, katakana)


def _allocate(notes, units):
    # Split sustained pitches if several syllables must share a note.
    if len(units) > len(notes):
        # Assign each extra syllable to the longest remaining subdivision.
        # Stable index ties keep equal-length notes in their original order.
        counts = [1] * len(notes)
        heap = [(note.start_sec - note.end_sec, i) for i, note in enumerate(notes)]
        heapq.heapify(heap)
        for _ in range(len(units) - len(notes)):
            _, i = heap[0]
            counts[i] += 1
            duration = notes[i].end_sec - notes[i].start_sec
            heapq.heapreplace(heap, (-duration / counts[i], i))
        parts = []
        for i, note in enumerate(notes):
            count = counts[i]
            step = (note.end_sec - note.start_sec) / count
            for j in range(count):
                parts.append(replace(note, id=f"{note.id}-{j}",
                                     start_sec=note.start_sec + step * j,
                                     end_sec=note.start_sec + step * (j + 1),
                                     sources=note.sources + ("syllable-split",)))
        notes = tuple(parts)

    groups, observed = [], []
    start = 0
    for i, syllable in enumerate(units, 1):
        end = round(i * len(notes) / len(units))
        group = notes[start:end]
        groups.append(tuple(n.id for n in group))
        observed.append(ObservedSingingUnit(
            kana_to_moras(syllable), Boundary(group[0].start_sec, 0.5, ("timing",)),
            None, Boundary(group[-1].end_sec, 0.5, ("timing",)), 0.5, ("timing",)))
        start = end
    return notes, groups, observed


def _split_anchor(note, attacks):
    if len(attacks) == 1:
        return (note,)
    # Keep the detected pitch span intact. Reserve room for every remaining
    # syllable even when the recognizer emits several in the same frame.
    width = min(.060, (note.end_sec - note.start_sec) / len(attacks))
    cuts = [note.start_sec]
    for i, attack in enumerate(attacks[1:], 1):
        latest = note.end_sec - width * (len(attacks) - i)
        cuts.append(min(latest, max(cuts[-1] + width, attack)))
    cuts.append(note.end_sec)
    return tuple(replace(note, id=f"{note.id}-{j}", start_sec=a, end_sec=b,
                         sources=note.sources + ("syllable-split",))
                 for j, (a, b) in enumerate(zip(cuts, cuts[1:])))


def _game_anchors(notes, attacks):
    # Compare nearby onsets with splitting a sustained pitch. In a long
    # sustain include the last onset before the search window as well.
    starts = [n.start_sec for n in notes]
    radius = .2
    costs = {-1: 0.0}
    history = []
    for t in attacks:
        left = max(0, bisect_right(starts, t - radius) - 1)
        right = max(1, bisect_right(starts, t + radius))
        current, parents = {}, {}
        for i in range(left, right):
            # A split costs one search radius, plus any displacement
            # needed to fit the attack and 60 ms of sound on this note.
            onset = abs(t - starts[i])
            split = radius + max(0, starts[i] - t, t - notes[i].end_sec + .06)
            current[i], parents[i] = min(
                (cost + (split if j == i else onset), j)
                for j, cost in costs.items() if j <= i)
        history.append(parents)
        costs = current
    index = min(costs, key=costs.get)
    path = []
    for parents in reversed(history):
        path.append(index)
        index = parents[index]
    return reversed(path)


def _nearest_anchors(notes, attacks):
    index = 0
    for t in attacks:
        while index + 1 < len(notes):
            attack = notes[index + 1].start_sec
            lead = min(.085, max(.025, .45 * (attack - notes[index].start_sec)))
            if t < attack - lead:
                break
            index += 1
        yield index


def _aligned_batches(notes, units, times, game=False):
    # CTC marks the first character. Estimate the vowel attack 60 ms later.
    cursor = 0
    attacks = []
    for unit in units:
        attacks.append(times[cursor] + .06)
        cursor += len(unit)
    anchors = _game_anchors if game else _nearest_anchors
    clusters = {}
    for index, unit, t in zip(anchors(notes, attacks), units, attacks, strict=True):
        clusters.setdefault(index, []).append((unit, t))

    result = []
    start = 0
    indices = list(clusters)
    for i, first in enumerate(indices):
        end = indices[i + 1] if i + 1 < len(indices) else len(notes)
        # Keep unassigned pitches as continuations. Only split the
        # anchor itself when several syllables start on that pitch.
        syllables, attacks = zip(*clusters[first])
        parts, groups, observed = _allocate(_split_anchor(notes[first], attacks), syllables)
        groups[0] = tuple(n.id for n in notes[start:first]) + groups[0]
        groups[-1] += tuple(n.id for n in notes[first + 1:end])
        result.append((notes[start:first] + parts + notes[first + 1:end], groups, observed))
        start = end
    return result


def _written_vowels(recognized, times, units, notes, groups, observed):
    """Give a written long vowel its own lyric only on an existing attack."""
    readings = [list(line["kana"]) for line in recognized]
    candidates = {}
    offset = 0
    for reading, line in zip(readings, recognized, strict=True):
        written = line.get("writtenKana", "")
        if len(written) == len(reading):
            for i, vowel in enumerate(written):
                if reading[i] == "ー" and vowel in "アイウエオ":
                    candidates[offset + i] = (reading, i, vowel)
        offset += len(reading)

    by_id = {n.id: n for n in notes}
    links, observations = [], []
    cursor = -1
    for unit, ids, observation in zip(units, groups, observed, strict=True):
        cursor += len(unit)
        # Use the same vowel delay and search radius as the GAME alignment.
        if (cursor in candidates and len(ids) > 1 and len(unit) > 1 and unit.endswith("ー")
                and abs(by_id[ids[-1]].start_sec - times[cursor] - .06) <= .2):
            reading, i, vowel = candidates[cursor]
            reading[i] = vowel
            for part, keys in ((unit[:-1], ids[:-1]), (vowel, ids[-1:])):
                links.append(keys)
                _, _, segment = _allocate(tuple(by_id[k] for k in keys), [part])
                observations.extend(segment)
        else:
            links.append(ids)
            observations.append(observation)
    return ["".join(r) for r in readings], links, observations


def _regularize_timing(notes, starts):
    # Look for a stable subdivision (4–14 pulses/sec) in the detector's
    # original attacks. Syllable splits must not vote for their own timing.
    if len(starts) < 48 or starts[-1] - starts[0] < 15:
        return notes, None
    sample = starts if len(starts) <= 128 else [starts[i * (len(starts) - 1) // 127]
                                              for i in range(128)]

    def strength(rate):
        omega = 1j * tau * rate / 60
        return abs(sum(exp(omega * t) for t in sample))

    rate = max(range(240, 841), key=strength)
    omega = tau * rate / 60
    sums = [0j]
    for t in starts:
        sums.append(sums[-1] + exp(1j * omega * t))
    if abs(sums[-1]) < .5 * len(starts):
        return notes, None

    # Share corrections at touching edges. Limit each side to half the
    # available slack so even very short notes and rests stay ordered.
    limits = {}
    previous = None
    for note in notes:
        a, b = note.start_sec, note.end_sec
        slack = max(0, (b - a - .060) / 2)
        limits[a] = min(limits.get(a, slack), slack)
        limits[b] = slack
        if previous is not None and previous < a:
            half_gap = (a - previous) / 2
            limits[previous] = min(limits[previous], half_gap)
            limits[a] = min(limits[a], half_gap)
        previous = b
    edges = {}
    for t, limit in limits.items():
        lo = bisect_left(starts, t - 15)
        hi = bisect_left(starts, t + 15)
        local = sums[hi] - sums[lo]
        # A sinusoidal correction leaves off-beat subdivisions between
        # pulses alone. Its maximum displacement is under 40 ms.
        delta = 0
        if hi - lo >= 8 and abs(local) >= .3 * (hi - lo):
            delta = sin(phase(local) - omega * t) / omega
        edges[t] = min(notes[-1].end_sec, max(0, t + max(-limit, min(limit, delta))))
    return tuple(replace(n, start_sec=edges[n.start_sec], end_sec=edges[n.end_sec])
                 for n in notes), rate


def _check_split_pitch(note, estimate):
    if "syllable-split" not in note.sources:
        return note
    pitch = estimate(note.start_sec, note.end_sec, note.midi_pitch)
    if pitch == note.midi_pitch:
        return note
    return replace(note, midi_pitch=pitch, sources=note.sources + ("vocal-autocorrelation",))


def browser_score(rows, lyrics, recognized=(), separated=False, detector="browser-yin",
                  kana_times=None, asr="base", split_pitch=None, phrase_pitches=None):
    sources = ("scnet", detector) if separated else (detector,)
    notes = tuple(NoteCandidate(f"pitch-{i}", start, end, pitch, confidence, sources, ("pitch",))
                  for i, (start, end, pitch, confidence) in enumerate(rows))
    if not notes:
        raise ValueError("音高を検出できません。歌声がはっきりした音源でお試しください。")
    lines = ["".join(line.split()) for line in lyrics.splitlines() if line.strip()]
    automatic = not lines and bool(recognized)
    if lines:
        source = "supplied-kana"
        readings = [katakana(line) for line in lines]
    elif recognized:
        source = {"base": "whisper-base-kuromoji", "small": "whisper-small-kuromoji",
                  "hybrid": "whisper-small-chibi-asr-v2-kuromoji",
                  "chibi": "chibi-asr-v2-kuromoji"}[asr]
        lines = [item["text"] for item in recognized]
        readings = [item["kana"] for item in recognized]
    else:
        source = "placeholder"
        lines = ["ラ" * min(16, len(notes) - i) for i in range(0, len(notes), 16)]
        readings = lines

    spans, units, batches = [], [], []
    aligned = (automatic and kana_times is not None
               and len(kana_times) == sum(map(len, readings)))
    timed = not aligned and automatic and len(notes) >= len(lines)
    for i, kana in enumerate(readings):
        try:
            units.extend(kana_to_syllables(kana))
        except ValueError:
            raise ValueError("歌詞にはひらがな・カタカナ・長音・空白だけを使ってください。") from None
        # Use ASR segment boundaries when there are enough pitches for each
        # line. Keep every pitch, including those between speech segments.
        if timed and i + 1 < len(lines):
            cut = recognized[i+1]["timestamp"][0]
            if cut is not None:
                end = sum((n.start_sec + n.end_sec) / 2 < cut for n in notes)
                end = max(1, min(end, len(notes) - (len(lines) - i - 1)))
                batches.append(_allocate(notes[:end], units))
                notes, units = notes[end:], []

    if aligned:
        starts = [note.start_sec for note in notes]
        batches = _aligned_batches(notes, units, kana_times, game=detector == "browser-game")
    else:
        batches.append(_allocate(notes, units))
    notes = tuple(n for candidates, _, _ in batches for n in candidates)
    groups = [g for _, ids, _ in batches for g in ids]
    observed = [u for _, _, observations in batches for u in observations]
    if aligned and detector == "browser-game" and any("writtenKana" in r for r in recognized):
        readings, groups, observed = _written_vowels(
            recognized, kana_times, units, notes, groups, observed)
    offset = 0
    for line, kana in zip(lines, readings, strict=True):
        spans.append(LyricSpan(line, (offset, offset + len(line)),
                               (ReadingCandidate(kana, source, 1.0),)))
        offset += len(line) + 1
    detail = ({"segments": list(recognized)} if automatic else {})
    if aligned:
        detail["kana_start_sec"] = kana_times
    # GAME provides a binary presence mask, not a pitch probability.
    pitch_detail = {"confidence_available": False} if detector == "browser-game" else {}
    if aligned and detector == "browser-game":
        notes, rate = _regularize_timing(notes, starts)
        if rate is not None:
            pitch_detail["pulses_per_minute"] = rate
        if separated and split_pitch is not None:
            notes = tuple(_check_split_pitch(n, split_pitch) for n in notes)
        if separated and rate and phrase_pitches is not None:
            rows = [(n.start_sec, n.end_sec, n.midi_pitch) for n in notes]
            pitches = phrase_pitches(rows, rate)
            notes = tuple(
                n if key == n.midi_pitch else replace(
                    n, midi_pitch=key, sources=n.sources + ("phrase-autocorrelation",))
                for n, key in zip(notes, pitches, strict=True))
    method = "reazon-kana-ctc" if aligned else "proportional-note-allocation"
    evidence = (Evidence("pitch", detector, "monophonic", 0.8, pitch_detail),
                Evidence("timing", source, method, 0.5, detail))
    ir = build_known_lyrics_document("\n".join(lines), spans, observed, evidence)
    links = tuple(Link(f"link-{i}", (unit.id,), ids,
                       "match" if len(ids) == 1 else "melisma",
                       0, 0.5, LinkCost(), ("timing",))
                  for i, (unit, ids) in enumerate(zip(ir.singing_units, groups, strict=True)))
    return from_linked_observations(replace(ir, note_candidates=notes, links=links))


def render(rows_json, lyrics, recognized_json="[]", separated=False, detector="browser-yin", times_json="null",
           asr="base", split_pitch=None, phrase_pitches=None):
    document = browser_score(json.loads(rows_json), lyrics, json.loads(recognized_json),
                             separated, detector, json.loads(times_json), asr, split_pitch, phrase_pitches)
    return {ext: exporter(document) for ext, (_, exporter) in EXPORTS.items()}
