#!/usr/bin/env python3
"""
demo_make_audio.py -- synthesize a structured demo birdsong.

Use this when you have no recording to hand (e.g. offline) and just want to
see birdsong3d.py work. It builds a ~22 s song from six recurring "syllable"
types so the 3D projection forms real, inspectable clusters and loops.

    python demo_make_audio.py            # -> demo_birdsong.wav

For real birds use a recording instead:
    python birdsong3d.py --input your_recording.wav --out bird
    python birdsong3d.py --species "European Goldfinch" --out goldfinch
"""

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter

SR = 22050
rng = np.random.default_rng(7)


def envelope(n, attack=0.01, release=0.04):
    """Smooth attack/release amplitude envelope of n samples."""
    e = np.ones(n)
    a = max(1, int(attack * SR))
    r = max(1, int(release * SR))
    e[:a] = np.linspace(0, 1, a)
    e[-r:] = np.linspace(1, 0, r)
    return e


def tone(freq_curve, harmonics=(1.0, 0.32, 0.12)):
    """Additive tone following a per-sample frequency curve (Hz)."""
    phase = 2 * np.pi * np.cumsum(freq_curve) / SR
    sig = np.zeros_like(phase)
    for k, amp in enumerate(harmonics, start=1):
        sig += amp * np.sin(k * phase)
    return sig


def bandnoise(n, lo, hi):
    """White noise band-passed between lo and hi Hz."""
    b, a = butter(4, [lo / (SR / 2), hi / (SR / 2)], btype="band")
    return lfilter(b, a, rng.standard_normal(n))


# ----- six syllable types -------------------------------------------------
# Each call randomises its parameters a little, so a "type" becomes a spread
# cloud rather than a single point -- closer to how a real bird varies.
def syl_upsweep():
    n = int((0.10 + 0.07 * rng.random()) * SR)
    f0 = 1900 + 700 * rng.random()
    f1 = 5400 + 1400 * rng.random()
    f = np.linspace(f0, f1, n) * (1 + 0.03 * rng.standard_normal())
    return tone(f) * envelope(n, 0.012, 0.05)


def syl_downsweep():
    n = int((0.11 + 0.08 * rng.random()) * SR)
    f0 = 5400 + 1400 * rng.random()
    f1 = 2100 + 800 * rng.random()
    f = np.linspace(f0, f1, n) * (1 + 0.03 * rng.standard_normal())
    return tone(f) * envelope(n, 0.012, 0.06)


def syl_trill():
    n = int((0.26 + 0.16 * rng.random()) * SR)
    fc = 3000 + 1400 * rng.random()
    rate = 20 + 22 * rng.random()
    t = np.arange(n) / SR
    f = fc + 180 * np.sin(2 * np.pi * (rate * 0.5) * t)
    am = 0.5 + 0.5 * np.sin(2 * np.pi * rate * t)
    return tone(f) * am * envelope(n, 0.02, 0.07)


def syl_buzz():
    n = int((0.11 + 0.09 * rng.random()) * SR)
    lo = 3200 + 1200 * rng.random()
    sig = bandnoise(n, lo, lo + 2600 + 1200 * rng.random())
    sig /= np.max(np.abs(sig)) + 1e-9
    return sig * envelope(n, 0.015, 0.05)


def syl_whistle():
    n = int((0.17 + 0.12 * rng.random()) * SR)
    fc = 3600 + 1500 * rng.random()
    t = np.arange(n) / SR
    f = fc + (70 + 90 * rng.random()) * np.sin(2 * np.pi * (4 + 4 * rng.random()) * t)
    return tone(f, harmonics=(1.0, 0.18)) * envelope(n, 0.03, 0.08)


def syl_twitter():
    parts = []
    base = 2700 + 900 * rng.random()
    for _ in range(4 + int(4 * rng.random())):
        n = int((0.035 + 0.025 * rng.random()) * SR)
        f = np.linspace(base, base + 1800 + 800 * rng.random(), n)
        parts.append(tone(f) * envelope(n, 0.006, 0.012))
        parts.append(np.zeros(int(0.016 * SR)))
    return np.concatenate(parts)


SYLLABLES = {
    "up": syl_upsweep, "down": syl_downsweep, "trill": syl_trill,
    "buzz": syl_buzz, "whistle": syl_whistle, "twitter": syl_twitter,
}

# ----- assemble a song from recurring motifs ------------------------------
MOTIFS = [
    ["up", "up", "trill"],
    ["whistle", "down", "twitter"],
    ["buzz", "trill", "up"],
    ["twitter", "twitter", "whistle"],
    ["down", "buzz", "up", "trill"],
]


def gap(seconds):
    return np.zeros(int(seconds * SR))


def build_song():
    out = [gap(0.25)]
    # play each motif, repeating several for loop-like recurring structure
    plan = [0, 1, 2, 0, 3, 4, 1, 2, 0, 3, 1, 4, 2, 3, 0, 1]
    for m in plan:
        for name in MOTIFS[m]:
            syl = SYLLABLES[name]()
            syl *= 0.6 + 0.4 * rng.random()           # vary loudness
            out.append(syl)
            out.append(gap(0.05 + 0.05 * rng.random()))  # gap between syllables
        out.append(gap(0.35 + 0.25 * rng.random()))       # gap between motifs
    song = np.concatenate(out)
    song += 0.004 * rng.standard_normal(song.size)        # faint air noise
    song /= np.max(np.abs(song)) + 1e-9
    return (song * 0.92).astype(np.float32)


if __name__ == "__main__":
    song = build_song()
    sf.write("demo_birdsong.wav", song, SR)
    print("wrote demo_birdsong.wav  (%.1f s, %d samples)"
          % (song.size / SR, song.size))
