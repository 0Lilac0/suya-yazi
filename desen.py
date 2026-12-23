"""desen - ebru.py'nin olaylarını t anındaki işlem listesine çevirir ve
her pikselin rengini, işlemleri tersten uygulayarak bulur."""
import math
import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
import ebru
from tekne import olaylar, abs2, İLK, su, lâl, üstübeç, zırnık

# Ekranda akan işlevlerin kendisi derlenir; ayrı bir kopya yok.
damla, tarak, burgu, iğne = (njit(fastmath=True, cache=True)(f) for f in (ebru.damla, ebru.tarak, ebru.burgu, ebru.iğne))
YAZI = "font/JetBrainsMono-Bold.ttf"
kaynak = open(ebru.__file__, encoding="utf8").read()


def lin(h):
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


#            gövde      kenar ışığı  harf
BOYA = np.array([[lin(h) for h in s] for s in (
    ("#3c0410", "#d3183a", "#ff8f7c"),    # lâl
    ("#070d36", "#2c4ecb", "#93b4ff"),    # çivit
    ("#02272b", "#0f9793", "#8cf2e2"),    # firuze
    ("#3a1c03", "#dc8d1d", "#ffe3a6"),    # zırnık
    ("#40372b", "#dccaa8", "#fff6e2"),    # üstübeç
    ("#100a2c", "#4334a6", "#ada2ff"),    # gece
    ("#03050c", "#0a1026", "#1a2748"),    # su
)])
ALTIN = lin("#ffc566") * 1.5


def yazı_dokusu(N=2048, sat=40, süt=88):
    """Kaynak kodun kendisi, döşenebilir harf dokusu olarak."""
    metin = " ".join(kaynak.split())
    f = ImageFont.truetype(YAZI, 40)
    im = Image.new("L", (N, N))
    d = ImageDraw.Draw(im)
    n = 0
    for r in range(sat):
        for c in range(süt):
            d.text((c * N / süt, r * N / sat + 1), metin[n % len(metin)], 255, font=f)
            n += 1
    a = np.asarray(im, np.float32) / 255
    return a, float(a.mean())


def yumuşak(x):
    x = min(max(x, 0.), 1.)
    return x * x * (3 - 2 * x)


_serp = {}


def _serpinti(t0, n, öd):
    if t0 not in _serp:
        r = np.random.default_rng(int(t0 * 100))
        _serp[t0] = [(t0 + .4 * i / n, complex(r.uniform(-1.05, 1.05), r.uniform(-1.35, 1.35)),
                      öd * r.uniform(.35, 1.35), int(r.choice([zırnık, su, üstübeç, su, lâl])))
                     for i in range(n)]
    return _serp[t0]


def yuvalar():
    for r in range(-4, 5):
        for c in range(-3, 4):
            yield complex(c * .48 + (r % 2) * .24, r * .415), (1 if (r + c) % 2 else -1)


def işlemler(t):
    """t anında suda olan her şey: [tür, x, z, a, b, c, d]"""
    L = []
    for (t0, tür, sat, d) in olaylar:
        τ = t - t0
        if t0 == İLK and -.054 < τ < .1:                   # ilk damla: boncuk suya değer değmez açılır
            c, öd, boya = d
            r = .105 * math.sqrt(1 - (min(τ, 0) / .054) ** 2)
            L.append((t0, (0, c.real, c.imag, max(r, öd * math.sqrt(1 - math.exp(-max(τ, 0) / .2))), boya, öd, 0)))
            continue
        if τ <= 0:
            continue
        if tür == "damla":
            c, öd, boya = d
            L.append((t0, (0, c.real, c.imag, öd * math.sqrt(1 - math.exp(-τ / .2)), boya, öd, 0)))
        elif tür == "serp":
            for (t1, c, r, b) in _serpinti(t0, *d):
                if t > t1:
                    L.append((t1, (0, c.real, c.imag, r * math.sqrt(1 - math.exp(-(t - t1) / .12)), b, r, 0)))
        elif tür == "gelgit":
            ara, güç, süre = d
            L.append((t0, (1, ara, güç, -1.9 + 3.9 * yumuşak(τ / süre), 0, 0, 0)))
        elif tür == "burgu":
            r, a, süre = d
            for i, (c, y) in enumerate(yuvalar()):
                gecik = .3 * min(abs(c) / 1.6, 1)
                L.append((t0 + i * 1e-5, (2, c.real, c.imag, r, y * a * yumuşak((τ - gecik) / (süre - .3 + .12)), 0, 0)))
        elif tür == "iğne":
            yön, güç = d
            L.append((t0, (3, yön.real, yön.imag, güç * yumuşak(τ / .26), 0, 0, 0)))
    L.sort(key=lambda e: e[0])
    return np.array([e[1] for e in L], float).reshape(-1, 7)


@njit(fastmath=True, cache=True)
def geri(p, op, n):
    """Pikselden başlayıp işlemleri tersine yürür: hangi damla, damlanın neresi?"""
    for o in range(n - 1, -1, -1):
        k = op[o, 0]
        if k == 0:
            c = complex(op[o, 1], op[o, 2])
            r = op[o, 3]
            d = p - c
            a = d.real * d.real + d.imag * d.imag
            if a < r * r:
                q = math.sqrt(a) / r
                R = op[o, 5]
                return int(op[o, 4]), q, R, d / r * R, o
            p = damla(p, c, r)
        elif k == 1:
            p = tarak(p, op[o, 1], op[o, 2], op[o, 3])
        elif k == 2:
            c = complex(op[o, 1], op[o, 2])
            if abs2(p - c) < op[o, 3] * op[o, 3]:          # yuvanın dışını boşuna hesaplama
                p = burgu(p, c, op[o, 3], op[o, 4])
        else:
            p = iğne(p, complex(op[o, 1], op[o, 2]), op[o, 3])
    return -1, 0., 1., 0j, 0


@njit(fastmath=True, cache=True)
def toplu_geri(X, Y, A, S, N, op, n, INK, Q, R, MX, MY, O):
    """geri()'nin toplu hali: N noktanın hepsine aynı işlemi birden uygular. Bir damlaya
       rastlayan nokta sıradan çıkar; S, sırada kalanların asıl yerini tutar."""
    for s in range(N):
        S[s] = s; INK[s] = -1
    for o in range(n - 1, -1, -1):
        k = op[o, 0]
        if k == 0:
            cx, cy, r = op[o, 1], op[o, 2], op[o, 3]
            var = 0
            for s in range(N):
                A[s] = (X[s] - cx) * (X[s] - cx) + (Y[s] - cy) * (Y[s] - cy)
                var += A[s] < r * r
            if var:
                kal = 0
                for s in range(N):
                    if A[s] < r * r:
                        i = S[s]
                        INK[i] = int(op[o, 4]); Q[i] = math.sqrt(A[s]) / r; R[i] = op[o, 5]; O[i] = o
                        MX[i] = (X[s] - cx) / r * op[o, 5]; MY[i] = (Y[s] - cy) / r * op[o, 5]
                    else:
                        X[kal] = X[s]; Y[kal] = Y[s]; S[kal] = S[s]
                        kal += 1
                N = kal
            for s in range(N):
                p = damla(complex(X[s], Y[s]), complex(cx, cy), r)
                X[s] = p.real; Y[s] = p.imag
        elif k == 1:
            for s in range(N):
                p = tarak(complex(X[s], Y[s]), op[o, 1], op[o, 2], op[o, 3])
                X[s] = p.real; Y[s] = p.imag
        elif k == 2:
            cx, cy, r = op[o, 1], op[o, 2], op[o, 3]
            var = 0
            for s in range(N):
                A[s] = (X[s] - cx) * (X[s] - cx) + (Y[s] - cy) * (Y[s] - cy)
                var += A[s] < r * r
            if var:                                        # yuvanın dışını boşuna hesaplama
                for s in range(N):
                    if A[s] < r * r:
                        p = burgu(complex(X[s], Y[s]), complex(cx, cy), r, op[o, 4])
                        X[s] = p.real; Y[s] = p.imag
        else:
            for s in range(N):
                A[s] = X[s] * op[o, 1] + Y[s] * op[o, 2]
            for s in range(N):
                if 0 < A[s] < 1:                           # kabar() dışarıda zaten sıfır
                    p = iğne(complex(X[s], Y[s]), complex(op[o, 1], op[o, 2]), op[o, 3])
                    X[s] = p.real; Y[s] = p.imag


@njit(fastmath=True, cache=True)
def renk(ink, q, R, m, o, BOYA, ALTIN, DOKU, ort, ayrıntı, taze):
    """Boyanın rengi: koyu cam gövde, ışıyan kenar, altın tahrir, içinde kod."""
    N = DOKU.shape[0]
    tx = DOKU[int(-m.imag * 860 + ink * 311 + o * 57) % N, int(m.real * 860 + ink * 97 + o * 131) % N]
    tx = ort + (tx - ort) * ayrıntı
    rim = (1 - q) * R
    e = .07 + .80 * math.exp(-rim / .045) + .10 * (1 - q)
    g = math.exp(-(rim / .0036) ** 2) * (.35 + .65 * ayrıntı) if R > .016 else 0.
    if ink == 6:
        g *= .8
    h = tx * (.42 + .30 * q) * taze
    r = [0., 0., 0.]
    for ch in range(3):
        v = BOYA[ink, 0, ch] * (1 - e) + BOYA[ink, 1, ch] * e
        v = v * (1 - h) + BOYA[ink, 2, ch] * h
        r[ch] = v * (1 - g) + g * ALTIN[ch]
    return r[0], r[1], r[2], g, tx


@njit(fastmath=True, cache=True)
def pişir(op, n, N, x0, x1, BOYA, ALTIN, DOKU, ort):
    """Deseni dokuya basar: taç yapraklar rengini buradan alır."""
    out = np.zeros((N, N, 5), np.float32)
    dx = (x1 - x0) / N
    for j in range(N):
        for i in range(N):
            for s in range(4):
                p = complex(x0 + (i + .25 + .5 * (s & 1)) * dx, x0 + (j + .25 + .5 * (s >> 1)) * dx)
                ink, q, R, m, o = geri(p, op, n)
                if ink < 0:
                    continue
                r, g, b, al, tx = renk(ink, q, R, m, o, BOYA, ALTIN, DOKU, ort, 1., 1.)
                out[j, i, 0] += r * .25
                out[j, i, 1] += g * .25
                out[j, i, 2] += b * .25
                out[j, i, 3] += .25 if ink != 6 else 0.
                out[j, i, 4] += tx * .25
    return out
