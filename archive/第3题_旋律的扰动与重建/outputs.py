"""Portable score and synthesized listening examples on the common quarter-note grid."""
import json
import wave
import xml.etree.ElementTree as ET

import mido
import numpy as np

from corpus import GRID, REST


def score_xml(events, path):
    root = ET.Element("score-partwise", version="4.0")
    listing = ET.SubElement(root, "part-list")
    part_def = ET.SubElement(listing, "score-part", id="P1")
    ET.SubElement(part_def, "part-name").text = "Melody"
    part = ET.SubElement(root, "part", id="P1")
    steps = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
    used = number = 0
    octave_shift = 0
    for pitch, ticks in events:
        remaining = ticks
        while remaining:
            if used == 0:
                number += 1
                measure = ET.SubElement(part, "measure", number=str(number))
                if number == 1:
                    attributes = ET.SubElement(measure, "attributes")
                    ET.SubElement(attributes, "divisions").text = str(GRID)
                    time = ET.SubElement(attributes, "time")
                    ET.SubElement(time, "beats").text = "4"
                    ET.SubElement(time, "beat-type").text = "4"
                    clef = ET.SubElement(attributes, "clef")
                    ET.SubElement(clef, "sign").text = "G"
                    ET.SubElement(clef, "line").text = "2"
            length = min(remaining, 4 * GRID - used)
            # MusicXML written octaves start at 0; MIDI 0..11 sound in octave -1.
            if pitch != REST and octave_shift != int(pitch < 12):
                octave_shift = int(pitch < 12)
                attrs = ET.SubElement(measure, "attributes")
                transpose = ET.SubElement(attrs, "transpose")
                ET.SubElement(transpose, "chromatic").text = "0"
                ET.SubElement(transpose, "octave-change").text = str(-octave_shift)
            n = ET.SubElement(measure, "note")
            if pitch == REST:
                ET.SubElement(n, "rest")
            else:
                tone = ET.SubElement(n, "pitch")
                ET.SubElement(tone, "step").text = steps[pitch % 12]
                if pitch % 12 in (1, 3, 6, 8, 10):
                    ET.SubElement(tone, "alter").text = "1"
                ET.SubElement(tone, "octave").text = str(pitch // 12 - 1 + octave_shift)
            ET.SubElement(n, "duration").text = str(length)
            ties = []
            if pitch != REST:
                if remaining < ticks:
                    ties.append("stop")
                if remaining > length:
                    ties.append("start")
            for tie in ties:
                ET.SubElement(n, "tie", type=tie)
            if ties:
                notations = ET.SubElement(n, "notations")
                for tie in ties:
                    ET.SubElement(notations, "tied", type=tie)
            used = (used + length) % (4 * GRID)
            remaining -= length
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def export(directory, label, events, bpm=96):
    events = np.asarray(events, dtype=int).tolist()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{label}.json").write_text(json.dumps(events), encoding="utf8")
    score_xml(events, directory / f"{label}.musicxml")
    song = mido.MidiFile(ticks_per_beat=480)
    track = song.add_track()
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    pending = 0
    rate = 32000
    elapsed_ticks = samples = 0
    with wave.open(str(directory / f"{label}.wav"), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        for pitch, duration in events:
            elapsed_ticks += duration
            end = round(elapsed_ticks * 60 * rate / (bpm * GRID))
            size = end - samples
            samples = end
            if pitch == REST:
                pending += duration * (480 // GRID)
                pcm = np.zeros(size, dtype="<i2")
            else:
                track.append(mido.Message("note_on", note=pitch, velocity=80, time=pending))
                track.append(mido.Message("note_off", note=pitch, velocity=0, time=duration * (480 // GRID)))
                pending = 0
                t = np.arange(size) / rate
                env = np.minimum(1, np.minimum(t / 0.012, (size / rate - t) / 0.025))
                freq = 440 * 2 ** ((pitch - 69) / 12)
                pcm = (13000 * env * np.sin(2 * np.pi * freq * t)).astype("<i2")
            wav.writeframesraw(pcm.tobytes())
    track.append(mido.MetaMessage("end_of_track", time=pending))
    song.save(directory / f"{label}.mid")

