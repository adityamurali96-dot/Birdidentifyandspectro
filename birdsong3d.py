#!/usr/bin/env python3
"""
birdsong3d -- Convert a bird recording into an animated 3D point cloud.

What it does
------------
    audio  ->  per-frame acoustic features (librosa)
           ->  UMAP projection of those features to 3D coordinates
           ->  a JSON point cloud  + static archive (CSV, spectrogram PNG)
           ->  a self-contained interactive HTML viewer (Three.js)

Each short time-slice ("frame") of the song becomes a sphere. Spheres that
sound alike land near each other; the thin lines connect consecutive frames
in time, tracing the trajectory the song draws through acoustic space.
The viewer plays the audio and lights up each sphere as it is sung.

Usage
-----
    # analyse a local recording
    python birdsong3d.py --input recording.wav --out goldfinch

    # fetch a recording from the Xeno-canto open database by species
    python birdsong3d.py --species "European Goldfinch" --out goldfinch

    # fetch a specific Xeno-canto recording by its catalogue number
    python birdsong3d.py --xc-id 581323 --out goldfinch

Outputs (written next to --out)
-------------------------------
    <out>_viewer.html      self-contained animated 3D viewer -- open in a browser
    <out>_data.json        the 3D point cloud (the static log / archive)
    <out>_features.csv     per-frame acoustic features (static log)
    <out>_spectrogram.png  mel spectrogram of the recording (static log)
    <out>_audio.wav        the analysed audio, mono 22050 Hz

Requirements
------------
    pip install librosa umap-learn soundfile matplotlib numpy scipy scikit-learn

Author: built with Claude. Inspired by 3D birdsong visualisations such as
@lucioarese's, and by UMAP-of-vocalisation research (Sainburg et al. 2020).
"""

import argparse
import base64
import csv
import json
import os
import sys
import urllib.parse
import urllib.request

import numpy as np

# librosa / umap are imported lazily inside functions so that --help is fast.

SR = 22050               # all audio is resampled to this sample rate
HOP = 512                # STFT hop length (frames are ~23 ms apart at 22.05 kHz)
N_FFT = 2048             # STFT window length
MAX_NODES = 2400         # hard cap on spheres for smooth rendering


# --------------------------------------------------------------------------
# 1. Getting the audio
# --------------------------------------------------------------------------
def fetch_xeno_canto(species=None, xc_id=None, dest_dir="."):
    """Download a recording from the Xeno-canto open bird-sound database.

    Returns the path to the downloaded audio file. Requires internet access.
    Xeno-canto API docs: https://xeno-canto.org/explore/api
    """
    if xc_id:
        query = "nr:%s" % xc_id
    elif species:
        query = species
    else:
        raise ValueError("fetch_xeno_canto needs either species or xc_id")

    api = "https://xeno-canto.org/api/2/recordings?query=" + urllib.parse.quote(query)
    print("  querying Xeno-canto: %s" % query)
    req = urllib.request.Request(api, headers={"User-Agent": "birdsong3d/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    recordings = meta.get("recordings", [])
    if not recordings:
        raise RuntimeError("Xeno-canto returned no recordings for: %s" % query)

    # Prefer the highest audio quality ('A' is best). Quality grades are A..E.
    def quality_key(r):
        return {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}.get(r.get("q", "E"), 5)

    recordings.sort(key=quality_key)
    rec = recordings[0]

    file_url = rec.get("file", "")
    if file_url.startswith("//"):
        file_url = "https:" + file_url
    if not file_url:
        raise RuntimeError("Xeno-canto recording %s has no downloadable file" % rec.get("id"))

    print("  match: XC%s  %s  (%s, quality %s, %s)"
          % (rec.get("id"), rec.get("en", "?"), rec.get("cnt", "?"),
             rec.get("q", "?"), rec.get("length", "?")))

    ext = os.path.splitext(rec.get("file-name", "audio.mp3"))[1] or ".mp3"
    out_path = os.path.join(dest_dir, "xc%s%s" % (rec.get("id", "rec"), ext))
    req2 = urllib.request.Request(file_url, headers={"User-Agent": "birdsong3d/1.0"})
    with urllib.request.urlopen(req2, timeout=120) as resp, open(out_path, "wb") as fh:
        fh.write(resp.read())
    print("  downloaded -> %s" % out_path)
    return out_path


def load_audio(path, max_seconds):
    """Load audio as mono at SR, optionally trimmed to the loudest window."""
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True)
    if y.size == 0:
        raise RuntimeError("Audio file is empty: %s" % path)

    # Trim leading/trailing near-silence so the cloud starts on real song.
    y, _ = librosa.effects.trim(y, top_db=30)

    max_len = int(max_seconds * SR)
    if y.size > max_len:
        # Keep the most energetic max_seconds window rather than a blind cut.
        win = max_len
        energy = np.convolve(y ** 2, np.ones(SR), mode="same")
        step = SR // 2
        best_start, best_e = 0, -1.0
        for start in range(0, y.size - win + 1, step):
            e = float(energy[start:start + win].sum())
            if e > best_e:
                best_e, best_start = e, start
        y = y[best_start:best_start + win]
        print("  trimmed to loudest %.0fs window" % max_seconds)
    return y


# --------------------------------------------------------------------------
# 2. Acoustic feature extraction
# --------------------------------------------------------------------------
def extract_features(y):
    """Compute per-frame acoustic features.

    Returns:
        feat_matrix : (n_frames, n_dims) float array  -- input to UMAP
        named       : dict of 1-D arrays for the features used for colour/size
        times       : (n_frames,) array of frame centre times in seconds
    """
    import librosa

    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))  # magnitude spectrogram

    rms       = librosa.feature.rms(S=S, frame_length=N_FFT, hop_length=HOP)[0]
    centroid  = librosa.feature.spectral_centroid(S=S, sr=SR)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=SR)[0]   # "spectral spread"
    flatness  = librosa.feature.spectral_flatness(S=S)[0]
    rolloff   = librosa.feature.spectral_rolloff(S=S, sr=SR)[0]
    contrast  = librosa.feature.spectral_contrast(S=S, sr=SR)        # (7, n)
    zcr       = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0]
    chroma    = librosa.feature.chroma_stft(S=S, sr=SR)              # (12, n)
    mfcc      = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, hop_length=HOP, n_fft=N_FFT)

    # Align every feature to the same frame count.
    n = min(x.shape[-1] for x in
            [S, rms[None], centroid[None], bandwidth[None], flatness[None],
             rolloff[None], contrast, zcr[None], chroma, mfcc])

    def clip(a):
        return a[..., :n]

    rms, centroid, bandwidth = clip(rms), clip(centroid), clip(bandwidth)
    flatness, rolloff, zcr   = clip(flatness), clip(rolloff), clip(zcr)
    contrast, chroma, mfcc   = clip(contrast), clip(chroma), clip(mfcc)

    # Chroma concentration: how peaked the pitch-class profile is in a frame
    # (uniform 12-tone energy ~= 0.083, a single pure pitch -> close to 1.0).
    chroma_sum = chroma.sum(axis=0) + 1e-9
    chroma_conc = chroma.max(axis=0) / chroma_sum

    feat_matrix = np.vstack([
        rms, centroid, bandwidth, flatness, rolloff, zcr,
        chroma_conc, contrast, chroma, mfcc,
    ]).T  # -> (n_frames, n_dims)

    times = librosa.frames_to_time(np.arange(n), sr=SR, hop_length=HOP)

    named = {
        "rms": rms, "centroid": centroid, "bandwidth": bandwidth,
        "flatness": flatness, "chroma": chroma_conc,
    }
    return feat_matrix, named, times


def gate_silence(named, keep_fraction_floor=0.06):
    """Return a boolean mask of frames loud enough to count as song."""
    rms = named["rms"]
    thr = max(rms.max() * keep_fraction_floor, np.percentile(rms, 35))
    mask = rms >= thr
    if mask.sum() < 12:               # never gate everything away
        mask = rms >= np.percentile(rms, 10)
    return mask


# --------------------------------------------------------------------------
# 3. Projection to 3D
# --------------------------------------------------------------------------
def project_3d(feat_matrix, n_neighbors=15, min_dist=0.06, seed=42):
    """Project the feature matrix to 3D with UMAP (PCA fallback for tiny data)."""
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(feat_matrix)
    n = X.shape[0]

    if n < 12:
        from sklearn.decomposition import PCA
        print("  few frames -- using PCA instead of UMAP")
        coords = PCA(n_components=3, random_state=seed).fit_transform(X)
    else:
        import umap
        reducer = umap.UMAP(
            n_components=3,
            n_neighbors=int(min(n_neighbors, n - 1)),
            min_dist=min_dist,
            metric="euclidean",
            random_state=seed,
        )
        coords = reducer.fit_transform(X)

    # Centre and scale into a tidy cube so the viewer camera framing is stable.
    coords = coords - coords.mean(axis=0)
    span = np.abs(coords).max() + 1e-9
    coords = coords / span * 1.6
    return coords.astype(float)


# --------------------------------------------------------------------------
# 4. Building the point cloud
# --------------------------------------------------------------------------
def build_pointcloud(coords, named, times, mask):
    """Assemble the node list + feature ranges for the viewer/JSON."""
    idx = np.where(mask)[0]

    # Subsample (uniformly in time) if there are more frames than MAX_NODES.
    if idx.size > MAX_NODES:
        pick = np.linspace(0, idx.size - 1, MAX_NODES).round().astype(int)
        idx = idx[pick]
        coords = coords  # coords already aligned to idx below

    def feat_range(arr):
        a = arr[idx]
        return [float(np.min(a)), float(np.max(a))]

    ranges = {
        "centroid": feat_range(named["centroid"]),
        "bandwidth": feat_range(named["bandwidth"]),
        "flatness": feat_range(named["flatness"]),
        "rms": feat_range(named["rms"]),
        "chroma": feat_range(named["chroma"]),
        "time": [float(times[idx].min()), float(times[idx].max())],
    }

    nodes = []
    for k, i in enumerate(idx):
        nodes.append({
            "i": k,
            "t": round(float(times[i]), 4),
            "p": [round(float(coords[k, 0]), 4),
                  round(float(coords[k, 1]), 4),
                  round(float(coords[k, 2]), 4)],
            "f": {
                "centroid": round(float(named["centroid"][i]), 2),
                "bandwidth": round(float(named["bandwidth"][i]), 2),
                "flatness": round(float(named["flatness"][i]), 5),
                "rms": round(float(named["rms"][i]), 5),
                "chroma": round(float(named["chroma"][i]), 4),
            },
        })
    return nodes, ranges


# --------------------------------------------------------------------------
# 5. Static archive: spectrogram PNG + features CSV
# --------------------------------------------------------------------------
def save_spectrogram(y, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa
    import librosa.display

    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    fig, ax = plt.subplots(figsize=(12, 4))
    img = librosa.display.specshow(mel_db, sr=SR, hop_length=HOP,
                                   x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Mel spectrogram")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_cloud_preview(nodes, ranges, path):
    """Render a static 3D snapshot of the point cloud (archival image)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    xs = [n["p"][0] for n in nodes]
    ys = [n["p"][1] for n in nodes]
    zs = [n["p"][2] for n in nodes]
    cent = np.array([n["f"]["centroid"] for n in nodes])
    rms = np.array([n["f"]["rms"] for n in nodes])
    cr, rr = ranges["centroid"], ranges["rms"]
    csp = (cr[1] - cr[0]) or 1.0
    rsp = (rr[1] - rr[0]) or 1.0
    sizes = 16 + 220 * ((rms - rr[0]) / rsp) ** 0.7

    fig = plt.figure(figsize=(9, 9), facecolor="#1a1c22")
    ax = fig.add_subplot(111, projection="3d", facecolor="#1a1c22")
    # faint trajectory
    ax.plot(xs, ys, zs, color="#9aa6c8", alpha=0.18, linewidth=0.7)
    sc = ax.scatter(xs, ys, zs, c=(cent - cr[0]) / csp, cmap="turbo",
                    s=sizes, depthshade=True, edgecolors="none")
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("Spectral centroid (normalised)", color="#cfd3da")
    cb.ax.yaxis.set_tick_params(color="#cfd3da")
    plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color="#cfd3da")
    ax.set_title("Point cloud (static snapshot) -- colour: spectral centroid",
                 color="#e8e8ee")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#1a1c22")
        axis.pane.set_alpha(1.0)
        axis.label.set_color("#9aa0ad")
    ax.tick_params(colors="#6a6f7b")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor="#1a1c22")
    plt.close(fig)


def save_features_csv(nodes, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["node", "time_s", "x", "y", "z",
                    "centroid_hz", "bandwidth_hz", "flatness", "rms", "chroma_conc"])
        for nd in nodes:
            w.writerow([nd["i"], nd["t"], nd["p"][0], nd["p"][1], nd["p"][2],
                        nd["f"]["centroid"], nd["f"]["bandwidth"],
                        nd["f"]["flatness"], nd["f"]["rms"], nd["f"]["chroma"]])


# --------------------------------------------------------------------------
# 6. Self-contained viewer
# --------------------------------------------------------------------------
def render_viewer(template_path, data_obj, audio_path, out_path):
    """Inject the point-cloud JSON and base64 audio into the HTML template."""
    with open(template_path, "r", encoding="utf-8") as fh:
        template = fh.read()

    with open(audio_path, "rb") as fh:
        audio_b64 = base64.b64encode(fh.read()).decode("ascii")

    html = template.replace("/*__DATA__*/", json.dumps(data_obj))
    html = html.replace("__AUDIO_DATA_URI__", "data:audio/wav;base64," + audio_b64)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Convert a bird recording into an animated 3D point cloud.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="path to a local audio file (wav/mp3/flac/ogg)")
    src.add_argument("--species", help="species name to fetch from Xeno-canto")
    src.add_argument("--xc-id", help="Xeno-canto catalogue number to fetch")
    ap.add_argument("--out", default="birdsong",
                    help="output basename / path prefix (default: birdsong)")
    ap.add_argument("--title", default=None, help="title shown in the viewer")
    ap.add_argument("--max-seconds", type=float, default=40.0,
                    help="analyse at most this many seconds (default: 40)")
    ap.add_argument("--neighbors", type=int, default=15,
                    help="UMAP n_neighbors -- higher = more global structure")
    ap.add_argument("--min-dist", type=float, default=0.06,
                    help="UMAP min_dist -- lower = tighter clusters")
    ap.add_argument("--template", default=None,
                    help="path to viewer_template.html (default: next to this script)")
    args = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.out)) or "."
    base = os.path.basename(args.out)
    os.makedirs(out_dir, exist_ok=True)

    template = args.template or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "viewer_template.html")
    if not os.path.exists(template):
        sys.exit("ERROR: viewer template not found: %s\n"
                 "Keep viewer_template.html next to birdsong3d.py, "
                 "or pass --template." % template)

    # ---- 1. obtain audio -------------------------------------------------
    print("[1/6] obtaining audio ...")
    if args.input:
        audio_src = args.input
        if not os.path.exists(audio_src):
            sys.exit("ERROR: input file not found: %s" % audio_src)
        title = args.title or os.path.splitext(os.path.basename(audio_src))[0]
    else:
        try:
            audio_src = fetch_xeno_canto(species=args.species, xc_id=args.xc_id,
                                         dest_dir=out_dir)
        except Exception as exc:
            sys.exit("ERROR: could not fetch from Xeno-canto: %s\n"
                     "Check your internet connection, or use --input "
                     "with a local file." % exc)
        title = args.title or (args.species or ("XC" + str(args.xc_id)))

    # ---- 2. load + features ---------------------------------------------
    print("[2/6] extracting acoustic features ...")
    y = load_audio(audio_src, args.max_seconds)
    feat_matrix, named, times = extract_features(y)
    mask = gate_silence(named)
    print("      %d frames, %d kept after silence gating" % (len(times), int(mask.sum())))

    # ---- 3. project to 3D -----------------------------------------------
    print("[3/6] projecting to 3D with UMAP ...")
    coords_all = project_3d(feat_matrix[mask], args.neighbors, args.min_dist)
    # Re-expand coords back to full length so build_pointcloud can index by mask.
    coords_full = np.zeros((len(times), 3))
    coords_full[mask] = coords_all
    idx = np.where(mask)[0]
    nodes_idx = idx
    if idx.size > MAX_NODES:
        pick = np.linspace(0, idx.size - 1, MAX_NODES).round().astype(int)
        nodes_idx = idx[pick]

    # Build nodes directly (coords aligned to mask order).
    coord_lookup = {int(i): coords_all[k] for k, i in enumerate(idx)}

    def feat_range(arr):
        a = np.array([arr[i] for i in nodes_idx])
        return [float(a.min()), float(a.max())]

    ranges = {
        "centroid": feat_range(named["centroid"]),
        "bandwidth": feat_range(named["bandwidth"]),
        "flatness": feat_range(named["flatness"]),
        "rms": feat_range(named["rms"]),
        "chroma": feat_range(named["chroma"]),
        "time": [float(times[nodes_idx].min()), float(times[nodes_idx].max())],
    }
    nodes = []
    for k, i in enumerate(nodes_idx):
        c = coord_lookup[int(i)]
        nodes.append({
            "i": k,
            "t": round(float(times[i]), 4),
            "p": [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)],
            "f": {
                "centroid": round(float(named["centroid"][i]), 2),
                "bandwidth": round(float(named["bandwidth"][i]), 2),
                "flatness": round(float(named["flatness"][i]), 5),
                "rms": round(float(named["rms"][i]), 5),
                "chroma": round(float(named["chroma"][i]), 4),
            },
        })
    print("      %d nodes in the point cloud" % len(nodes))

    # ---- 4. write audio + static archive --------------------------------
    print("[4/6] writing static archive (audio, csv, spectrogram) ...")
    import soundfile as sf
    audio_out = os.path.join(out_dir, base + "_audio.wav")
    sf.write(audio_out, y, SR)

    csv_out = os.path.join(out_dir, base + "_features.csv")
    save_features_csv(nodes, csv_out)

    png_out = os.path.join(out_dir, base + "_spectrogram.png")
    try:
        save_spectrogram(y, png_out)
    except Exception as exc:
        print("      (spectrogram skipped: %s)" % exc)
        png_out = None

    cloud_out = os.path.join(out_dir, base + "_cloud3d.png")
    try:
        save_cloud_preview(nodes, ranges, cloud_out)
    except Exception as exc:
        print("      (3D snapshot skipped: %s)" % exc)
        cloud_out = None

    data_obj = {
        "title": title,
        "duration": round(float(len(y) / SR), 3),
        "nodeCount": len(nodes),
        "ranges": ranges,
        "nodes": nodes,
    }

    # ---- 5. write JSON (the static log) ---------------------------------
    print("[5/6] writing point-cloud JSON ...")
    json_out = os.path.join(out_dir, base + "_data.json")
    with open(json_out, "w", encoding="utf-8") as fh:
        json.dump(data_obj, fh, indent=1)

    # ---- 6. render the self-contained viewer ----------------------------
    print("[6/6] rendering interactive viewer ...")
    viewer_out = os.path.join(out_dir, base + "_viewer.html")
    render_viewer(template, data_obj, audio_out, viewer_out)

    print("\nDone. Open this in a browser:")
    print("  " + viewer_out)
    print("\nStatic archive:")
    print("  " + json_out)
    print("  " + csv_out)
    if png_out:
        print("  " + png_out)
    if cloud_out:
        print("  " + cloud_out)
    print("  " + audio_out)


if __name__ == "__main__":
    main()
