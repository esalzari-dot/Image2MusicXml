"""Scrive il MIDI: una traccia per parte, testo sulle note e accordi come etichette."""

from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path

import mido

from .score import MeasureInfo, Score, chord_label

TICKS = 480


def playback_order(info: list[MeasureInfo], navigation: dict[str, int] | None = None) -> list[int]:
    """Battute nell'ordine in cui si suonano, con ritornelli, finali 1/2, D.S./D.C., coda e fine.

    Dopo un D.S. o D.C. i ritornelli non si ripetono più e si prende l'ultimo finale, come d'uso.

    Tollera i segni incompleti: senza inizio si riparte dall'ultimo ritornello o dall'inizio.
    """
    order: list[int] = []
    start, i, turn = 0, 0, 1
    done: set[int] = set()
    nav = navigation or {}
    returned = False  # siamo nel tratto rifatto dopo il D.S.
    jumped = False
    while i < len(info) and len(order) < 20 * len(info) + 1:
        measure = info[i]
        if returned:
            last = i
            while measure.volta and last + 1 < len(info) and info[last + 1].volta:
                last += 1
            if measure.volta and measure.volta != max(m.volta for m in info[i : last + 1]):
                i += 1
                continue
            order.append(i)
            if i == nav.get("fine"):
                break
            if i == nav.get("to_coda") and nav.get("coda", -1) > i:
                i, returned = nav["coda"], False
                start, turn = i, 1
                continue
            i += 1
            continue
        if measure.repeat_start and i != start:
            start, turn = i, 1
        if measure.volta and measure.volta != turn and any(m.volta == turn for m in info[i:]):
            i += 1
            continue
        order.append(i)
        if measure.repeat_end and i not in done:
            done.add(i)
            turn += 1
            i = start
            continue
        if i == nav.get("jump") and not jumped:
            i, returned, jumped = nav.get("segno", 0), True, True
            continue
        if measure.repeat_end:
            start, turn = i + 1, 1
        elif measure.volta and (i + 1 == len(info) or info[i + 1].volta != measure.volta) and not measure.repeat_end:
            start, turn = i + 1, 1
        i += 1
    return order


def write_midi(score: Score, path: Path) -> None:
    order = playback_order(score.info, score.navigation)
    starts, now = [], F(0)
    for i in order:
        starts.append(now)
        now += score.info[i].length

    file = mido.MidiFile(ticks_per_beat=TICKS, charset="utf-8")
    control: list[tuple[F, int, mido.MetaMessage]] = [
        (F(0), 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(score.tempo)))
    ]
    if score.title:
        control.append((F(0), 0, mido.MetaMessage("track_name", name=score.title)))
    major = {-7: "Cb", -6: "Gb", -5: "Db", -4: "Ab", -3: "Eb", -2: "Bb", -1: "F", 0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#"}
    last_time = last_key = None
    for at, i in zip(starts, order):
        info = score.info[i]
        if info.time != last_time:
            control.append((at, 1, mido.MetaMessage("time_signature", numerator=info.time[0], denominator=info.time[1])))
            last_time = info.time
        if info.key != last_key:
            control.append((at, 1, mido.MetaMessage("key_signature", key=major.get(info.key, "C"))))
            last_key = info.key
        for chord in score.chords:
            if chord.measure == i and chord.chord:
                control.append((at + chord.beat, 2, mido.MetaMessage("marker", text=chord_label(chord.chord, score.italian))))
    file.tracks.append(_track(control))

    channels = [c for c in range(16) if c != 9]
    for number, part in enumerate(p for p in score.parts if not p.silent):
        channel = channels[number % len(channels)]
        messages = [
            (F(0), 0, mido.MetaMessage("track_name", name=part.name)),
            (F(0), 0, mido.Message("program_change", channel=channel, program=part.program)),
        ]
        sounding: dict[int, tuple[F, F]] = {}  # nota -> (inizio, fine)
        notes: list[tuple[F, F, int]] = []
        for at, i in zip(starts, order):
            events = sorted(part.measures[i], key=lambda e: (e.onset, not e.grace))
            for event in events:
                begin = at + event.onset
                length = event.dur
                if event.grace:
                    begin, length = max(F(0), begin - F(1, 8)), F(1, 8)
                for note in event.notes:
                    held = sounding.get(note.midi)
                    if note.tie_stop and held and held[1] == begin:
                        sounding[note.midi] = (held[0], begin + length)
                    else:
                        if held:
                            notes.append((held[0], min(held[1], begin) if held[0] < begin else held[1], note.midi))
                        sounding[note.midi] = (begin, begin + length)
                for verse, (kind, text) in sorted(event.lyrics.items()):
                    if verse == 1:
                        # Convenzione dei file karaoke: lo spazio chiude la parola
                        tail = "" if kind in ("begin", "middle") else " "
                        messages.append((begin, 1, mido.MetaMessage("lyrics", text=text + tail)))
        notes += [(a, b, pitch) for pitch, (a, b) in sounding.items()]
        for begin, end, pitch in notes:
            messages.append((begin, 2, mido.Message("note_on", channel=channel, note=pitch, velocity=84)))
            messages.append((end, -1, mido.Message("note_off", channel=channel, note=pitch, velocity=0)))
        file.tracks.append(_track(messages))
    file.save(str(path))


def _track(messages: list) -> mido.MidiTrack:
    track = mido.MidiTrack()
    last = 0
    for at, _, message in sorted(messages, key=lambda m: (m[0], m[1])):
        tick = round(at * TICKS)
        track.append(message.copy(time=max(0, tick - last)))
        last = max(last, tick)
    return track
