"""Synthesize the 20-second Qin army score as 48 kHz stereo PCM."""
import argparse
from pathlib import Path
import sys
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.circuit_sim import CLOCK_PERIOD, FPS, FRAME_COUNT, HERO_GATE_DELAY  # noqa: E402

RATE = 48_000
DURATION = FRAME_COUNT / FPS


def _curve(t, opening, closing):
    phase = np.clip((t - opening) / (closing - opening), 0, 1)
    return phase * phase * (3 - 2 * phase)


def _noise_band(length, low, high, rng):
    frequency = np.fft.rfftfreq(length, 1 / RATE)
    edges = np.minimum(frequency / low, 1) ** 2
    edges *= np.minimum(high / np.maximum(frequency, 1), 1) ** 4
    color = np.fft.irfft(np.fft.rfft(rng.standard_normal(length)) * edges, n=length)
    return color / max(color.std(), 1e-12)


def _taiko(time, rng):
    impact = _noise_band(len(time), 160, 1150, rng)
    pitch_bend = 2 * np.pi * (44 * time + 2.6 * (1 - np.exp(-23 * time)))
    skin = (np.sin(pitch_bend) + 0.40 * np.sin(1.72 * pitch_bend + 0.4))
    attack = 1 - np.exp(-260 * time)
    return attack * (0.81 * skin * np.exp(-4.3 * time) + impact * 0.19 * np.exp(-39 * time))


def _bell(time, frequency):
    partials = ((1, 0.72, 2.5), (2.205, 0.31, 3.5), (3.01, 0.22, 4.4),
                (4.13, 0.18, 6.1), (5.42, 0.095, 9.3), (7.17, 0.086, 12.5))
    return (1 - np.exp(-680 * time)) * sum(
        level * np.sin(2 * np.pi * frequency * ratio * time + 0.19 * ratio) * np.exp(-decay * time)
        for ratio, level, decay in partials
    )


def _add_event(output, t0, sound, pan, gain):
    first = round(t0 * RATE)
    count = min(len(sound), len(output) - first)
    if count > 0:
        theta = (pan + 1) * np.pi / 4
        output[first:first+count] += sound[:count, None] * gain * (np.cos(theta), np.sin(theta))


def synthesize():
    length = round(DURATION * RATE)
    rng = np.random.default_rng(3337)
    time = np.arange(length) / RATE
    output = np.zeros((length, 2))
    air = _noise_band(length, 56, 570, rng)
    side = _noise_band(length, 95, 860, rng)
    gust = 0.42 + 0.35 * np.sin(2 * np.pi * 0.132 * time + 0.4) ** 2 + 0.22 * np.sin(time * 2.04) ** 2
    output += (air[:, None] * 0.031 + side[:, None] * (0.019, -0.019)) * gust[:, None]

    clock = CLOCK_PERIOD / FPS
    drum_time = np.arange(int(1.35 * RATE)) / RATE
    bell_time = np.arange(int(2.75 * RATE)) / RATE
    for beat in range(int(DURATION / clock)):
        t0 = beat * clock
        gain = 0.29 + 0.09 * (beat % 4 == 0) + 0.11 * _curve(t0, 6, 14)
        _add_event(output, t0 + 0.025, _taiko(drum_time, rng), 0.12 * (-1) ** beat, gain)
        if beat in (3, 5, 7, 9, 11, 12, 13, 15, 16, 17, 18):
            _add_event(output, t0 + 0.54, _taiko(drum_time, rng), (-1) ** beat * 0.55, gain * 0.45)
        if beat >= 2 or beat == 0:
            note = (146.83, 174.61, 220.0, 196.0, 261.63, 293.66)[beat % 6]
            _add_event(output, t0 + HERO_GATE_DELAY / FPS, _bell(bell_time, note),
                       (-1) ** beat * 0.56, 0.075 + 0.019 * (beat % 4 == 0))
    for onset, note in ((53, 220.0), (53 + HERO_GATE_DELAY, 293.66), (78, 174.61), (78 + HERO_GATE_DELAY, 146.83)):
        _add_event(output, onset / FPS, _bell(bell_time, note), -0.28 if onset % 2 else 0.32, 0.095)

    for channel, sign in enumerate((-1, 1)):
        drone = np.zeros(length)
        for index, frequency in enumerate((36.71, 55.0, 73.42, 110.0, 146.83, 174.61, 220.0)):
            modulation = 0.14 * np.sin(time * (1.7 + 0.21 * index) + sign * 0.4)
            phase = 2 * np.pi * frequency * (1 + sign * 0.0011 * (index + 1)) * time + modulation
            age = _curve(time, 10.1 + 0.69 * index, 16.3 + 0.19 * index)
            grit = 0.23 * np.sin(2 * phase + 0.31) + 0.10 * np.sin(3 * phase + 0.63)
            drone += (np.sin(phase) + grit) * (0.205 / (1 + 0.39 * index)) * age
        output[:, channel] += drone * (0.91 + 0.09 * np.sin(time * 2.3 + sign))
    # A diffuse desert tail, followed by a sample-exact editorial end.
    dry = output.copy()
    for delay, gain in ((0.101, 0.12), (0.183, 0.095), (0.281, 0.058), (0.451, 0.037)):
        offset = round(delay * RATE)
        output[offset:] += gain * dry[:-offset, ::-1]
    envelope = _curve(time, 0, 0.019) * (1 - _curve(time, 19.34, DURATION))
    score = np.tanh(output) * envelope[:, None]
    return np.asarray(np.round(score * (0.94 * 32767 / np.max(np.abs(score)))), dtype="<i2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.out), "wb") as output:
        output.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        output.writeframes(synthesize().tobytes())
    print(f"{args.out} · {DURATION:.3f}s · {RATE} Hz · stereo PCM")


if __name__ == "__main__":
    main()
