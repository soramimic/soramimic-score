"""Compile browser pitch observations with supplied or recognized Japanese lyrics."""

from dataclasses import replace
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


def _aligned_batches(notes, units, times):
    # CTC timestamps mark the first character of each written syllable.
    # Estimate the vowel attack 60 ms later. For nearby detected notes,
    # allow a further 25–85 ms of onset uncertainty.
    index = cursor = 0
    clusters = {}
    for unit in units:
        t = times[cursor] + .06
        cursor += len(unit)
        while index + 1 < len(notes):
            attack = notes[index + 1].start_sec
            lead = min(.085, max(.025, .45 * (attack - notes[index].start_sec)))
            if t < attack - lead:
                break
            index += 1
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


def browser_score(rows, lyrics, recognized=(), separated=False, detector="browser-yin",
                  kana_times=None, asr="base"):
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
    offset = 0
    for i, (line, kana) in enumerate(zip(lines, readings, strict=True)):
        try:
            units.extend(kana_to_syllables(kana))
        except ValueError:
            raise ValueError("歌詞にはひらがな・カタカナ・長音・空白だけを使ってください。") from None
        spans.append(LyricSpan(line, (offset, offset + len(line)),
                               (ReadingCandidate(kana, source, 1.0),)))
        offset += len(line) + 1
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
        batches = _aligned_batches(notes, units, kana_times)
    else:
        batches.append(_allocate(notes, units))
    notes = tuple(n for candidates, _, _ in batches for n in candidates)
    groups = [g for _, ids, _ in batches for g in ids]
    observed = [u for _, _, observations in batches for u in observations]
    detail = ({"segments": list(recognized)} if automatic else {})
    if aligned:
        detail["kana_start_sec"] = kana_times
    # GAME provides a binary presence mask, not a pitch probability.
    pitch_detail = {"confidence_available": False} if detector == "browser-game" else {}
    method = "reazon-kana-ctc" if aligned else "proportional-note-allocation"
    evidence = (Evidence("pitch", detector, "monophonic", 0.8, pitch_detail),
                Evidence("timing", source, method, 0.5, detail))
    ir = build_known_lyrics_document("\n".join(lines), spans, observed, evidence)
    links = tuple(Link(f"link-{i}", (unit.id,), ids,
                       "match" if len(ids) == 1 else "melisma",
                       0, 0.5, LinkCost(), ("timing",))
                  for i, (unit, ids) in enumerate(zip(ir.singing_units, groups, strict=True)))
    return from_linked_observations(replace(ir, note_candidates=notes, links=links))


def render(rows_json, lyrics, recognized_json="[]", separated=False, detector="browser-yin", times_json="null", asr="base"):
    document = browser_score(json.loads(rows_json), lyrics, json.loads(recognized_json),
                             separated, detector, json.loads(times_json), asr)
    return {ext: exporter(document) for ext, (_, exporter) in EXPORTS.items()}
