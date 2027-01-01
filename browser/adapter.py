"""Compile browser pitch observations with optional user-supplied kana."""

from dataclasses import replace
import json

from soramimic_score.alignment import ObservedSingingUnit, build_known_lyrics_document
from soramimic_score.document import from_linked_observations
from soramimic_score.exports import EXPORTS
from soramimic_score.ir import Boundary, Evidence, Link, LinkCost, NoteCandidate
from soramimic_score.japanese import (LyricSpan, ReadingCandidate, kana_to_moras,
                                     kana_to_syllables, katakana)


def browser_score(rows, lyrics):
    notes = tuple(NoteCandidate(f"pitch-{i}", start, end, pitch, confidence,
                                ("browser-yin",), ("pitch",))
                  for i, (start, end, pitch, confidence) in enumerate(rows))
    if not notes:
        raise ValueError("音高を検出できません。伴奏のない歌声でお試しください。")
    lines = ["".join(line.split()) for line in lyrics.splitlines() if line.strip()]
    source = "supplied-kana" if lines else "placeholder"
    if not lines:
        lines = ["ラ" * min(16, len(notes) - i) for i in range(0, len(notes), 16)]
    spans, units = [], []
    offset = 0
    for line in lines:
        kana = katakana(line)
        try:
            syllables = kana_to_syllables(kana)
        except ValueError:
            raise ValueError("歌詞にはひらがな・カタカナ・長音・空白だけを使ってください。") from None
        spans.append(LyricSpan(line, (offset, offset + len(line)),
                               (ReadingCandidate(kana, source, 1.0),)))
        units.extend(syllables)
        offset += len(line) + 1

    # Split sustained pitches if several syllables must share a note.
    if len(units) > len(notes):
        parts = []
        for i, note in enumerate(notes):
            count = round((i + 1) * len(units) / len(notes)) - len(parts)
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
    evidence = (Evidence("pitch", "browser-yin", "monophonic", 0.8),
                Evidence("timing", source, "proportional-note-allocation", 0.5))
    ir = build_known_lyrics_document("\n".join(lines), spans, observed, evidence)
    links = tuple(Link(f"link-{i}", (unit.id,), ids,
                       "match" if len(ids) == 1 else "melisma",
                       0, 0.5, LinkCost(), ("timing",))
                  for i, (unit, ids) in enumerate(zip(ir.singing_units, groups, strict=True)))
    return from_linked_observations(replace(ir, note_candidates=notes, links=links))


def render(rows_json, lyrics):
    document = browser_score(json.loads(rows_json), lyrics)
    return {ext: exporter(document) for ext, (_, exporter) in EXPORTS.items()}
