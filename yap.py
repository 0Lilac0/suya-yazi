"""yap - kareleri paralel çizer, müziği ekler, videoyu yazar.

    python3 yap.py                      # suya-yazi.mp4: 1080x1920, 60 fps
    python3 yap.py --onizle             # onizleme.mp4: 360x640, 12 fps
    python3 yap.py --onizle --t 8 11    # yalnız 8.-11. saniyeler
"""
import argparse
import glob
import hashlib
import os
import subprocess
import sys
import time

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np

_s = None


def _kur(ölçek, ss):
    global _s
    from goruntu import Sahne
    _s = Sahne(ölçek, ss)


def _parça(iş):
    yol, kareler, fps, küçült = iş
    from goruntu import W, H
    w, h = W // küçült, H // küçült
    geçici = yol + ".tmp.mkv"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                          "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0", geçici], stdin=subprocess.PIPE)
    for i in kareler:
        im = _s.kare(i / fps)
        if küçült > 1:
            im = im.reshape(h, küçült, w, küçült, 3).mean((1, 3))
        r = np.random.default_rng(i)                       # titreşim: koyu geçişlerde bantlaşmayı önler
        im = im * 255 + (r.random(im.shape, np.float32) + r.random(im.shape, np.float32) - 1.0) * 1.1 + .5
        p.stdin.write(np.clip(im, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg")
    os.replace(geçici, yol)
    return yol


def iz(*ayar):
    """Kareler, onları çizen kodun izini taşıyan klasörde durur: kod değişince yeniden çizilirler."""
    kod = "".join(open(p, encoding="utf8").read() for p in sorted(glob.glob("*.py")) if p not in ("yap.py", "ses.py", "sayfa.py"))
    return hashlib.md5((kod + repr(ayar)).encode()).hexdigest()[:10]


def çiz(klasör, ölçek, ss, fps, küçült, t0, t1, işçi, adım=20):
    os.makedirs(klasör, exist_ok=True)
    a, b = round(t0 * fps), round(t1 * fps)
    işler, hepsi = [], []
    for i in range(a, b, adım):
        son = min(i + adım, b)
        yol = os.path.join(klasör, f"p{i:05d}-{son:05d}.mkv")
        hepsi.append(yol)
        if not os.path.exists(yol):                        # yarım kalırsa kaldığı yerden sürer
            işler.append((yol, list(range(i, son)), fps, küçült))
    baş = time.time()
    if işler:
        with mp.get_context("spawn").Pool(min(işçi, len(işler)), _kur, (ölçek, ss)) as havuz:
            for n, y in enumerate(havuz.imap_unordered(_parça, işler), 1):
                g = time.time() - baş
                print(f"{n}/{len(işler)} parça  {g:6.0f} sn  kalan ~{g / n * (len(işler) - n):5.0f} sn", flush=True)
    liste = os.path.join(klasör, "liste.txt")
    with open(liste, "w") as f:
        f.writelines(f"file '{os.path.abspath(y)}'\n" for y in hepsi)
    return liste


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onizle", action="store_true")
    ap.add_argument("--fps", type=int, default=0)
    ap.add_argument("--t", type=float, nargs=2, default=(0, 18))
    ap.add_argument("--klasor", default="")
    ap.add_argument("--cikti", default="")
    ap.add_argument("--isci", type=int, default=os.cpu_count())
    ap.add_argument("--crf", type=int, default=21)
    a = ap.parse_args()
    fps = a.fps or (12 if a.onizle else 60)
    ölçek, küçült, adım = (.3, 3, 9) if a.onizle else (1., 1, 20)
    klasör = a.klasor or os.path.join(".onbellek", "kareler-" + iz(ölçek, küçült, fps))
    liste = çiz(klasör, ölçek, 2, fps, küçült, *a.t, a.isci, adım)
    ses = ["-ss", str(a.t[0]), "-i", "ses.wav"] if os.path.exists("ses.wav") else []
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-r", str(fps), "-f", "concat", "-safe", "0", "-i", liste, *ses,
                        "-map", "0:v", *(["-map", "1:a", "-c:a", "aac", "-b:a", "320k", *"-aac_tns 0 -aac_pns 0 -aac_is 0".split(), "-shortest"] if ses else []),
                        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf),
                        "-x264-params", "aq-mode=3:aq-strength=0.9:deblock=-1,-1", "-profile:v", "high", "-color_primaries", "bt709", "-color_trc", "bt709",
                        "-colorspace", "bt709", "-movflags", "+faststart", a.cikti or ("onizleme.mp4" if a.onizle else "suya-yazi.mp4")])
    sys.exit(r.returncode)
