"""ses - özgün müzik, tamamı sentez. Notaların zamanı ebru.py'nin olay kaydından gelir:
her damla bir kanun teli, tarak bir glissando, mahyanın her harfi bir çıngırak.
9/8 aksak (2+2+2+3), re üzerinde nihavent; yankı dairesel olduğu için döngü dikişsizdir."""
import math
import numpy as np
from numba import njit
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
import ebru  # noqa: F401  (partisyonu çalıştırır)
from desen import _serpinti
from tekne import olaylar, DÖNGÜ, NOTA, İLK

SR = 48000
N = int(DÖNGÜ * SR)
ÖLÇÜ = 9 * NOTA
r = np.random.default_rng(9)
AD = {"C": 0, "C#": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "Bb": 10, "B": 11}
DİZİ = [2, 4, 5, 7, 9, 10, 13]                                   # re nihavent (yeden: do diyez)


def hz(n):
    """'D4' → frekans; sayı ise midi"""
    if isinstance(n, str):
        n = AD[n[:-1]] + 12 * (int(n[-1]) + 1)
    return 440 * 2 ** ((n - 69) / 12)


def basamak(i):
    """dizinin i. sesi (0 = D4), midi"""
    return 60 + DİZİ[i % 7] + 12 * (i // 7)


class Kanal:
    def __init__(s): s.x = np.zeros((2, N))
    def ekle(s, x, t, pan=0., g=1.):
        i = (int(round(t * SR)) + np.arange(len(x))) % N          # döngünün sonundan başına taşar
        a = (min(max(pan, -1), 1) + 1) * math.pi / 4
        s.x[0, i] += x * g * math.cos(a) * 1.414
        s.x[1, i] += x * g * math.sin(a) * 1.414


kanun, ney, perde, vurma, suy, çın = (Kanal() for _ in range(6))
sos = lambda tür, f, m=2: butter(m, np.asarray(f) / (SR / 2), tür, output="sos")


# ── çalgılar ─────────────────────────────────────────────────────────────
@njit(cache=True)
def _tel(f, n, s, rho, exc):
    d = 48000. / f
    M = int(d - s - .15)
    fr = d - s - M
    c = (1 - fr) / (1 + fr)
    y = np.zeros(n)
    p = lp0 = ap0 = 0.
    for i in range(n):
        t = y[i - M] if i >= M else 0.
        lp = (1 - s) * t + s * p
        p = t
        ap = c * lp + lp0 - c * ap0
        lp0, ap0 = lp, ap
        y[i] = (exc[i] if i < len(exc) else 0.) + rho * ap
    return y


def tel(f, süre=2.6, parlak=.5, yer=.13, t60=2.2):
    """Karplus-Strong tel, kanundaki gibi üçlü düzen"""
    n = int(süre * SR)
    y = np.zeros(n)
    for k, sent in enumerate((-2.6, 0, 3.1)):
        g = f * 2 ** (sent / 1200)
        P = int(SR / g) + 1
        e = r.uniform(-1, 1, P)
        e = sosfilt(sos("low", min(1200 + 9000 * parlak, 20000), 1), e)
        q = max(int(P * yer), 1)
        e = e - np.concatenate([np.zeros(q), e[:-q]])
        e /= np.abs(e).max() + 1e-9
        z = _tel(g, n, .5 - .22 * parlak, 10 ** (-3 / (g * t60)), e)
        y += np.roll(z, k * 21) * (1, .9, .8)[k]
    y[:48] *= np.linspace(0, 1, 48)
    y *= np.minimum(1, (n - np.arange(n)) / (.25 * SR))
    y = y + .5 * sosfilt(sos("band", (380, 1100), 1), y)                # gövde tınısı
    return y / 3.2


def damla_sesi(f, güç=1.):
    """Suya düşen damla: yükselen perdeli, hızla sönen kabarcık"""
    n = int(.34 * SR); t = np.arange(n) / SR
    fr = f * (1 + 1.1 * np.minimum(t / .055, 1.6) ** 1.4 * .5)
    y = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t / .048) * np.minimum(t / .002, 1)
    t2 = np.maximum(t - .045, 0)
    y += .5 * np.sin(2 * np.pi * np.cumsum(fr * 1.52) / SR) * np.exp(-t2 / .03) * (t > .045) * np.minimum(t2 / .002, 1)
    tık = sosfilt(sos("band", (1800, 6000)), r.normal(0, 1, n)) * np.exp(-t / .004) * .25
    return (y + tık) * güç


def düm(g=1., f=74, süre=1.1):
    n = int(süre * SR); t = np.arange(n) / SR
    y = np.zeros(n)
    for m, a, s in ((1, 1, .30), (1.59, .45, .16), (2.14, .28, .11), (2.65, .16, .08)):
        fr = f * m * (1 + .55 * np.exp(-t / .022))
        y += a * np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t / s)
    kiriş = sosfilt(sos("band", (900, 3800)), r.normal(0, 1, n)) * np.exp(-t / .07) * .05
    vur = sosfilt(sos("low", 900), r.normal(0, 1, n)) * np.exp(-t / .006) * .5
    return (y + kiriş + vur) * np.minimum(t / .001, 1) * g


def tek(g=1.):
    n = int(.30 * SR); t = np.arange(n) / SR
    y = sosfilt(sos("band", (650, 3400)), r.normal(0, 1, n)) * np.exp(-t / .022)
    for f, a, s in ((385, .5, .06), (742, .32, .04), (1190, .2, .03)):
        y += a * .5 * np.sin(2 * np.pi * f * t) * np.exp(-t / s)
    return y * np.minimum(t / .0008, 1) * g * .7


def çıngırak(f, g=1., süre=2.4):
    n = int(süre * SR); t = np.arange(n) / SR
    y = sum(a * np.sin(2 * np.pi * f * m * t + p) * np.exp(-t / s) for m, a, s, p in
            ((1, 1, .75, 0), (2.004, .35, .5, 1), (2.76, .28, .30, 2), (5.40, .12, .12, .5), (8.93, .05, .05, 1.2)))
    return y * np.minimum(t / .0015, 1) * g * np.minimum(1, (n - np.arange(n)) / (.2 * SR))


def perde_sesi(notalar, süre, giriş, çıkış, parlak=1500, g=1.):
    """Yumuşak yaylı perdesi; iki kanal için ayrı faz"""
    n = int((süre + çıkış) * SR); t = np.arange(n) / SR
    env = np.clip(t / giriş, 0, 1) ** 1.3 * np.clip((süre + çıkış - t) / çıkış, 0, 1) ** 1.6
    out = np.zeros((2, n))
    for nota in notalar:
        f0 = hz(nota)
        for v in range(5):
            f = f0 * 2 ** ((v - 2) * 4.2 / 1200)
            a = r.uniform(0, 6.28); lf = r.uniform(.12, .35)
            ph = 2 * np.pi * f * t + a + .6 * np.sin(2 * np.pi * lf * t + a)
            y = np.zeros(n)
            for h in range(1, 13):
                if f * h > 7000: break
                y += np.sin(h * ph + h * a) / h ** 1.35 / (1 + (f * h / parlak) ** 2)
            p = (v - 2) / 2.2
            out[0] += y * math.sqrt(.5 - .5 * p); out[1] += y * math.sqrt(.5 + .5 * p)
    return out * env * g / (len(notalar) ** .6 * 5)


def ney_ezgisi(notalar, g=1.):
    """[(başlangıç, süre, nota)] - perdeler arasında kayarak bağlanır"""
    t0 = notalar[0][0]; son = notalar[-1][0] + notalar[-1][1]
    n = int((son - t0 + .7) * SR); t = np.arange(n) / SR + t0
    f = np.zeros(n); a = np.zeros(n)
    for i, (b, s, nt) in enumerate(notalar):
        m = (t >= b) & (t < b + s + (.7 if i == len(notalar) - 1 else 0))
        f[m] = math.log2(hz(nt))
        q = t[m] - b
        a[m] = (.72 + .28 * np.minimum(q / .25, 1)) * (1 if i < len(notalar) - 1 else np.clip(1 - (q - s * .55) / (.7 + s * .45), 0, 1) ** 1.6)
    from scipy.ndimage import gaussian_filter1d
    f = gaussian_filter1d(f, .028 * SR, mode="nearest")
    a = gaussian_filter1d(a * np.minimum((t - t0) / .22, 1) ** 1.2, .02 * SR)
    vib = np.clip((t - t0 - .5) / .8, 0, 1) * (.0045 + .002 * np.sin(2 * np.pi * .31 * t))
    f = 2 ** (f + vib * np.sin(2 * np.pi * 5.1 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    tit = 1 + .05 * np.sin(2 * np.pi * 5.1 * t + .8)
    y = sum(k * np.sin(h * ph + p) for h, k, p in ((1, 1, 0), (2, .42, .4), (3, .30, 1.1), (4, .09, 2), (5, .05, .7)))
    nef = r.normal(0, 1, n)
    b1 = sosfilt(sos("band", (900, 2600), 1), nef) * .16 + sosfilt(sos("band", (3500, 8500), 1), nef) * .05
    b1 *= .55 + .45 * (np.sin(ph) * .5 + .5)                             # nefes perdeyle birlikte titreşir
    return (y * .60 * tit + b1 * 1.0) * a * g


def hışırtı(süre, f0, f1, g=1.):
    """Tarağın suyu yarması: merkezi kayan bant gürültüsü"""
    n = int(süre * SR); y = r.normal(0, 1, n); out = np.zeros(n)
    K = 14
    for k in range(K):
        a, b = k * n // K, (k + 1) * n // K
        f = f0 * (f1 / f0) ** (k / (K - 1))
        z = sosfilt(sos("band", (f * .72, min(f * 1.4, 20000)), 1), y)
        w = np.clip(1 - np.abs(np.arange(n) - (a + b) / 2) / (n / K), 0, 1)
        out += z * w
    t = np.arange(n) / n
    return out * np.sin(np.pi * t) ** 1.5 * g


# ── partisyon ────────────────────────────────────────────────────────────
Ö = lambda k: İLK + k * ÖLÇÜ                                                # k. ölçünün başı
ezgi = iter(["D4", "A4", "Bb4", "A4", "G4", "A4", "Bb4", "D5", "D4", "F4", "A4", "C#5", "E5"])
iğne_no = 0
for t, tür, sat, d in olaylar:
    if tür == "damla":
        c, öd, b = d
        nt = next(ezgi); f = hz(nt); pan = float(np.clip(c.real * 1.1, -.7, .7))
        hatip = t > 6
        kanun.ekle(tel(f, 3.0, .62, t60=2.8), t, pan, .60 if hatip else .85)
        kanun.ekle(tel(f * 2, 2.2, .75, t60=1.8), t + .006, pan, .30)
        if t == İLK: kanun.ekle(tel(f / 2, 3.6, .45, t60=3.6), t, 0, .8)
        suy.ekle(damla_sesi(f * 2 if f < 420 else f), t, pan * .8, .36 if hatip else .52)
        for i in range(9):                                              # harfler satırdan kopar
            x = r.random()
            kanun.ekle(tel(hz(basamak(int(r.integers(14, 25)))), .5, .9, t60=.45), (İLK - .98 if t == İLK else t - .54) + .40 * x, pan * x, .030 + .030 * x)
    elif tür == "serp":
        for i, (t1, c, rr, b) in enumerate(_serpinti(t, *d)):
            nt = basamak(int(r.integers(11, 21)))
            suy.ekle(damla_sesi(hz(nt), .5), t1, c.real * .8, .16 + rr * 1.4)
            if i % 2 == 0: kanun.ekle(tel(hz(nt), .9, .8, t60=.8), t1, c.real * .8, .12)
    elif tür == "gelgit":
        süre = d[2]
        suy.ekle(hışırtı(süre + .25, 420, 2600, .24), t - .05, -.45); suy.ekle(hışırtı(süre + .25, 2400, 500, .18), t - .05, .45)
        n = 22
        for i in range(n):                                              # kanun glissandosu
            x = i / (n - 1)
            kanun.ekle(tel(hz(basamak(i)), 1.6, .7, t60=1.5), t + süre * (x ** .85) * .97, -.6 + 1.2 * x, .42 + .22 * x)
    elif tür == "burgu":
        süre = d[2]
        suy.ekle(hışırtı(süre + .3, 600, 1500, .16), t, 0)
        yol = [14, 16, 18, 17, 15, 13, 11, 12, 14, 16, 15, 13, 11, 9, 11, 13, 15, 18]   # dönen figür (La7 üzerinde)
        for i, k in enumerate(yol):
            a = i / len(yol) * 4 * math.pi
            kanun.ekle(tel(hz(basamak(k)), 1.3, .72, t60=1.2), t + süre * i / len(yol), .65 * math.sin(a), .46)
    elif tür == "iğne":
        k = [4, 6, 8, 9, 11, 10, 11, 13, 15, 16, 18, 20][iğne_no]; iğne_no += 1
        kanun.ekle(tel(hz(basamak(k)), 1.1, .78, t60=1.0), t, .6 * d[0].real, .36 + .022 * iğne_no)
        suy.ekle(hışırtı(.12, 1500, 4200, .10), t, .6 * d[0].real)
    elif tür == "mahya":
        harfler = sum(len(w) for w in d[0].split())
        for i in range(harfler):
            nt = ["A5", "C6", "D6", "F6", "E6", "D6", "F6", "A5", "D6", "F6", "A6", "C6"][i % 12]
            çın.ekle(çıngırak(hz(nt), .20 + (.12 if i in (0, 7, 11) else 0)), t + 1.25 * i / harfler, -.4 + .8 * i / harfler)
    elif tür == "dağıt":                                                # lale harflere dağılır
        for i in range(90):
            x = r.random() ** .8
            nt = basamak(int(r.integers(12, 24)))
            çın.ekle(çıngırak(hz(nt), .040 * (1 - .5 * x), 1.2), t + 1.35 * x, r.uniform(-.9, .9))
            if i % 3 == 0: kanun.ekle(tel(hz(nt), .8, .85, t60=.7), t + 1.35 * x, r.uniform(-.9, .9), .09)
        suy.ekle(hışırtı(1.6, 4200, 700, .13), t - .1, 0)
    elif tür == "yağdır":                                               # harfler panele düşer
        for i in range(120):
            x = (i / 120) ** .92
            n = int(.03 * SR); q = np.arange(n) / SR
            tık = sosfilt(sos("band", (1500 + 1800 * r.random(), 6500), 1), r.normal(0, 1, n)) * np.exp(-q / .0035)
            vurma.ekle(tık, .52 + t + 1.18 * x + r.uniform(-.012, .012), r.uniform(-.6, .3), .10 * r.uniform(.5, 1.1))
        for i, k in enumerate([21, 19, 18, 16, 14, 12, 11, 9, 7]):
            kanun.ekle(tel(hz(basamak(k)), 2.2, .6, t60=2.0), t + i * NOTA, .5 - .11 * i, .34 - .020 * i)

# damla asılı: tek tel, uzak; sonra düşüş
kanun.ekle(tel(hz("A4"), 2.4, .4, t60=2.6), Ö(9), .2, .30)
kanun.ekle(tel(hz("E5"), 2.4, .4, t60=2.4), Ö(9) + 2 * NOTA, -.2, .22)

n = int(.46 * SR); q = np.arange(n) / n                                     # damlanın düşüşü
suy.ekle(np.sin(2 * np.pi * np.cumsum(hz("D7") * 2 ** (-2.0 * q ** 1.7)) / SR) * q ** 1.5 * np.minimum((1 - q) * 30, 1), İLK - .46, 0, .035)
q = perde_sesi("D4 A4 D5".split(), 1.35, 1.30, .05, 3200, .55)              # suya değmeden önceki yükseliş
perde.x[:, (int((İLK - 1.38) * SR) + np.arange(q.shape[1])) % N] += q * np.linspace(0, 1, q.shape[1]) ** 1.5

# eşlik: lale açılırken aksak arpej
for k, seq in ((4, "D4 A4 F4 D5 A4 E5 F5 D5 A4"), (5, "Bb3 F4 D5 Bb4 F4 D5 F5 D5 Bb4"), (6, "F4 C5 A4 F5 C5 A5 F5 C5 A4"), (7, "G4 D5 Bb4 G5 D5 Bb4 A5 E5 C#5")):
    for i, nt in enumerate(seq.split()):
        kanun.ekle(tel(hz(nt), 2.0, .55, t60=1.8), Ö(k) + i * NOTA + r.uniform(-.004, .004), .5 * math.sin(i * 1.9), (.30 if i in (0, 2, 4, 6) else .20) * (1 if k < 7 else .8 - .05 * i))

# usul
for k in range(0, 8):
    dolu = 4 <= k <= 6
    g = {0: .55, 1: .55, 2: .5, 3: .55, 4: .95, 5: 1.0, 6: .95, 7: .45}[k]
    vurma.ekle(düm(1.0), Ö(k), 0, .62 * g * (1.25 if k == 0 else 1))
    if k in (1, 3) or dolu:
        vurma.ekle(düm(.8, 82, .7), Ö(k) + 6 * NOTA, 0, .42 * g)
    for i, v in ((2, .5), (4, .62), (7, .42), (8, .55)):
        if k == 0 or (k == 7 and i > 4): continue
        vurma.ekle(tek(v), Ö(k) + i * NOTA + r.uniform(-.003, .003), .28 if i % 4 else -.2, .34 * g)
        if dolu and i in (4, 8): vurma.ekle(tek(v * .4), Ö(k) + (i + .5) * NOTA, -.3, .30 * g)
vurma.ekle(düm(1.0, 46, 2.2), İLK, 0, .55)
vurma.ekle(düm(1.0, 46, 2.4), Ö(4), 0, .60)
vurma.ekle(düm(1.0, 49, 2.6), Ö(5), 0, .55)
for a, b, g in ((Ö(4) - 1.0, 1.0, .20), (Ö(5) - .8, .8, .16)):            # ters nefes: kalkıştan önce
    x = hışırtı(b * 1.02, 900, 6500, 1.0) * np.linspace(0, 1, int(b * 1.02 * SR)) ** 2
    suy.ekle(x, a, 0, g * 3.2)

# armoni
AKOR = [("D2 A2 D3 F3 A3", 1.0), ("Bb1 F2 D3 F3 A3", 1.0), (("G2 D3 G3 Bb3 D4", "A2 E3 G3 C#4 E4"), .9), ("A1 A2 E3 G3 C#4", 1.05),
        ("D2 A2 F3 A3 D4 E4", 1.5), ("Bb1 F2 D3 F3 Bb3 D4", 1.6), ("F2 C3 F3 A3 C4 G4", 1.6), ("G2 D3 Bb3 D4 F4", 1.35),
        (("A1 E3 G3 C#4", "D2 A2 D3 F3 A3"), 1.0), ("D2 A2 D3 A3", .75)]
for k, (a, g) in enumerate(AKOR):
    for j, q in enumerate(a if isinstance(a, tuple) else (a,)):
        s = ÖLÇÜ / (2 if isinstance(a, tuple) else 1)
        x = perde_sesi(q.split(), s, .30, .9, 1100 + 900 * (g - .7), g)
        i = (int((Ö(k) + j * s - .06) * SR) + np.arange(x.shape[1])) % N
        perde.x[:, i] += x

# ney: lale sudan kalkarken girer, döngü kapanırken söner
E = [(Ö(4), .4, "A4"), (Ö(4) + .4, 1.4, "D5"), (Ö(5), .8, "F5"), (Ö(5) + .8, .4, "E5"), (Ö(5) + 1.2, .6, "F5"), (Ö(6), 1.4, "A5"), (Ö(6) + 1.4, .4, "G5"),
     (Ö(7), .6, "F5"), (Ö(7) + .6, .2, "G5"), (Ö(7) + .8, 1.0, "E5"), (Ö(8), .6, "C#5"), (Ö(8) + .6, 1.1, "D5")]
ney.ekle(ney_ezgisi(E), Ö(4), -.08, 1.)


# ── karışım ──────────────────────────────────────────────────────────────
def yankı(x, t60=2.9, ön=.022):
    """Dairesel evrişim: kuyruk döngünün başına taşar"""
    n = int(3.4 * SR); t = np.arange(n) / SR
    out = np.zeros_like(x)
    for c in range(2):
        q = np.random.default_rng(100 + c).normal(0, 1, n)
        ir = (sosfilt(sos("low", 1200, 1), q) * 10 ** (-3 * t / t60) + sosfilt(sos("band", (1200, 5200), 1), q) * 10 ** (-3 * t / (t60 * .62))
              + sosfilt(sos("high", 5200, 1), q) * 10 ** (-3 * t / (t60 * .30)) * .7)
        ir *= np.minimum(t / .012, 1)
        ir = np.concatenate([np.zeros(int(ön * SR)), ir]); ir /= math.sqrt((ir ** 2).sum())
        k = np.zeros(N); k[:len(ir)] = ir
        y = .8 * x[c] + .2 * x[1 - c]
        out[c] = np.fft.irfft(np.fft.rfft(y) * np.fft.rfft(k), N)
    return out


def dairesel(f, x):
    """Süzgeci döngü üzerinde iki tur çalıştır, ikinciyi al (dikişte iz kalmaz)"""
    return sosfilt(f, np.concatenate([x, x], -1), axis=-1)[..., N:]


K = [(kanun, 1.55, .30), (ney, .155, .45), (perde, .185, .35), (vurma, .46, .15), (suy, .62, .32), (çın, .30, .50)]


def karıştır():
    kuru = sum(k.x * g for k, g, _ in K)
    ıslak = yankı(dairesel(sos("high", 170), sum(k.x * g * w for k, g, w in K)))
    m = dairesel(sos("high", 32), kuru + ıslak * .9)
    m = m / np.abs(m).max()
    return m


if __name__ == "__main__":
    import re
    import subprocess
    m = karıştır()

    def ölç(x):
        wavfile.write("ses.wav", SR, (np.clip(np.concatenate([x, x], 1), -1, 1).T * 32767).astype(np.int16))
        s = subprocess.run(["ffmpeg", "-hide_banner", "-i", "ses.wav", "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
        s = s[s.rindex("Summary"):]
        return float(re.search(r"I:\s+(-?[\d.]+)", s)[1]), float(re.search(r"Peak:\s+(-?[\d.]+)", s)[1])

    g = 1.
    for _ in range(4):                                                    # yumuşak doyum + -14 LUFS hedefi
        y = np.tanh(m * g * 1.15) / 1.15
        y = y * min(1, .86 / np.abs(y).max())
        I, tepe = ölç(y)
        g *= 10 ** ((-14.0 - I) / 20)
    wavfile.write("ses.wav", SR, (np.random.default_rng(0).uniform(-.5, .5, (N, 2)) + y.T * 32767).round().astype(np.int16))
    print(f"ses.wav  {N / SR:.1f} sn  {I:.1f} LUFS  tepe {tepe:.1f} dBTP")
