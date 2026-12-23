"""harf - kod paneli ve uçan harfler."""
import io
import keyword
import math
import tokenize
import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
from desen import kaynak
from tekne import olaylar, DÖNGÜ, lâl, çivit, firuze, zırnık, üstübeç, gece, su

W, H = 1080, 1920
SOL, ARA, PUNTO = 56, 41, 30            # sol boşluk, satır aralığı, harf boyu
EN = 18                                 # harf genişliği (tam piksel)
OTUR = 17.5                             # yağan harfler bu anda yerini panele bırakır
TEPE = 1432                             # ilk satırın üstü (kaydırma sıfırken)
satırlar = kaynak.rstrip("\n").split("\n")

RENK = dict(yazı="#aeb9d6", yorum="#5d7a8c", anahtar="#c58af0", işlev="#ffd48a", sayı="#f0a66a", dizgi="#7fe3d4", işaret="#7480a3")
BOYA_RENK = {"lâl": "#ff5a6b", "çivit": "#7d9bff", "firuze": "#4fd8c8", "zırnık": "#ffbe55", "üstübeç": "#f4e6c8", "gece": "#a596ff", "su": "#6f8fc0"}
BOYA_NO = {lâl: "lâl", çivit: "çivit", firuze: "firuze", zırnık: "zırnık", üstübeç: "üstübeç", gece: "gece", su: "su"}
hx = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255


def _renkler():
    """Her harfin rengi: boya adları kendi renginde yazılır."""
    R = [[RENK["yazı"]] * len(s) for s in satırlar]
    for k in tokenize.generate_tokens(io.StringIO(kaynak).readline):
        (r, a), (r2, b), m = k.start, k.end, k.string
        if r != r2 or not m.strip():
            continue
        c = None
        if k.type == tokenize.COMMENT: c = RENK["yorum"]
        elif k.type == tokenize.NUMBER: c = RENK["sayı"]
        elif k.type == tokenize.STRING: c = RENK["dizgi"]
        elif k.type == tokenize.NAME:
            if m in BOYA_RENK: c = BOYA_RENK[m]
            elif keyword.iskeyword(m): c = RENK["anahtar"]
            elif satırlar[r - 1][b:b + 1] == "(": c = RENK["işlev"]
        elif k.type == tokenize.OP: c = RENK["işaret"]
        if c:
            for i in range(a, b): R[r - 1][i] = c
    return R


RENKLER = _renkler()
_f = ImageFont.truetype("font/JetBrainsMono-Medium.ttf", PUNTO)


def maske(ch, f, w, h, y=0):
    im = Image.new("L", (w, h))
    ImageDraw.Draw(im).text((0, y), ch, 255, font=f)
    return np.asarray(im, np.float32) / 255


HARFLER = sorted(set(kaynak) - {"\n", " "})
NO = {c: i for i, c in enumerate(HARFLER)}
M1 = np.stack([maske(c, _f, EN, ARA) for c in HARFLER])                                  # paneldeki boyda
_b = ImageFont.truetype("font/JetBrainsMono-Bold.ttf", 60)
M2 = np.stack([maske(c, _b, 36, 82) for c in HARFLER])                                   # uçanlar için büyük


def _tomar():
    """Bütün kod, tek uzun resimde (RGB * a, a)"""
    T = np.zeros((len(satırlar) * ARA, W, 4), np.float32)
    for r, s in enumerate(satırlar):
        for c, ch in enumerate(s):
            if ch != " ":
                m = M1[NO[ch]]
                q = T[r * ARA:(r + 1) * ARA, SOL + c * EN:SOL + (c + 1) * EN]
                q[..., :3] += m[..., None] * hx(RENKLER[r][c])
                q[..., 3] += m
    return T


TOMAR = _tomar()


# ── hangi satır ne zaman yanar ───────────────────────────────────────────
def yum(x):
    x = min(max(x, 0.), 1.)
    return x * x * (3 - 2 * x)


def _satır_zamanı():
    """[(geçişin başı, süresi, satır)] - şerit, hareket sürdükçe onu yapan satırda durur;
    yalnız ilk damla düşene dek damla() işlevi satır satır okunur."""
    E = [(-1.0, .09, 1)]
    for t, tür, s, d in olaylar:
        if len(E) == 1:
            ara = [k for k in range(2, s) if satırlar[k - 1].strip()]
            E += [(-.54 + 1.06 * i / len(ara), .09, k) for i, k in enumerate(ara)]
        g = min(.09 + .018 * (s - E[-1][2]), .24)
        E.append((t - (.28 if tür == "damla" else g), g, s))
    return E


_t, _g, _s = np.array(_satır_zamanı(), float).T


def yanan(t):
    """(şeridin yeri, satır, geçişten beri geçen süre)"""
    if t > 16.5: t -= DÖNGÜ
    i = max(int(np.searchsorted(_t, t, "right")) - 1, 0)
    a = _s[max(i - 1, 0)]
    return a + (_s[i] - a) * yum((t - _t[i]) / _g[i]), int(_s[i]), t - _t[i]


def _kaydırma():
    """Kaydırma: yanan satırın yumuşatılmış hali; başta ve sonda tam duruş."""
    n = 4000
    t = np.linspace(-1, 16, n)
    i = np.searchsorted(_t, t, "right") - 1
    y = np.maximum(_s[np.clip(i, 0, len(_s) - 1)] - KONUM, 0)
    from scipy.ndimage import gaussian_filter1d
    y = gaussian_filter1d(y, YUMUŞAK * n / 17, mode="nearest")
    y[t < .15] = 0
    g = np.clip((t - .15) / .8, 0, 1); y *= g * g * (3 - 2 * g)
    return t, y


KONUM, YUMUŞAK = 6.2, .42                # şeridin paneldeki yeri (satır), kaymanın yumuşaklığı (sn)
_kt, _ky = _kaydırma()


def kayma(t):
    if t > 15.62: return 0.
    return float(np.interp(t, _kt, _ky))


def vurgu(t, s):
    """Şerit, o an damlayan boyanın rengini alır."""
    if t > 16.5: t -= DÖNGÜ
    ad = None
    for t0, tür, sat, d in olaylar:
        if tür == "damla" and sat == s and (ad is None or t0 - .28 <= t):
            ad = BOYA_NO[d[2]]
    return ad


def panel(img, t):
    """img: 0-1 sRGB kare (H, W, 3); panel üstüne işlenir."""
    y0 = 1330
    y = np.arange(y0, H) + .5
    alt = np.clip((y - 1340) / 110, 0, 1); alt = (alt * alt * (3 - 2 * alt))[:, None, None]
    zemin = np.array([.0085, .0135, .0290], np.float32)
    img[y0:] = img[y0:] * (1 - alt * .97) + zemin * alt
    silin = yum((t - 15.25) / .40) if t < 15.7 else 0.             # eski yazı suya karışır
    gizli = 15.25 < t < OTUR
    yer, ss, τ = yanan(t)
    k = kayma(t)
    # yanan satırın şeridi
    yv = TEPE + (yer - 1 - k) * ARA + ARA / 2
    güç = (1 - silin) if t < 15.7 else yum((t - 16.95) / .3)
    ad = vurgu(t, ss)
    ren = hx(BOYA_RENK[ad]) if ad else hx("#4668b8")
    d = np.abs(y - yv) - ARA / 2
    m = np.clip(.5 - d, 0, 1)[:, None, None] * güç
    x = np.linspace(0, 1, W)[None, :, None]
    canlı = .15 + .22 * math.exp(-τ / .22)
    img[y0:] += m * ren * canlı * (1 - .75 * x)
    # yazı
    ust = np.clip((y - 1392) / 62, 0, 1) * np.clip((H + 6 - y) / 150, 0, 1)
    parla = .56 + .50 * np.exp(-(np.maximum(np.abs(y - yv) - 12, 0) / 52) ** 2) * güç
    kay = y - TEPE + k * ARA - .5 - (silin * 26)
    i = np.floor(kay).astype(int); a = (kay - i)[:, None, None].astype(np.float32)
    n = len(TOMAR)
    A = np.where(((i >= 0) & (i < n))[:, None, None], TOMAR[np.clip(i, 0, n - 1)], 0)
    if float(a.max()) > 1e-4:
        B = np.where(((i + 1 >= 0) & (i + 1 < n))[:, None, None], TOMAR[np.clip(i + 1, 0, n - 1)], 0)
        A = A * (1 - a) + B * a
    g = (ust * parla)[:, None, None]
    if gizli:
        g = g * (1 - silin) if t < 15.7 else g * 0
    img[y0:] = img[y0:] * (1 - A[..., 3:] * np.minimum(g, 1)) + A[..., :3] * g
    return ust, parla


def harf_yeri(r, c, t=0.):
    """r. satır c. sütundaki harfin ekrandaki merkezi"""
    return SOL + c * EN + EN / 2, TEPE + (r - kayma(t)) * ARA + ARA / 2


# ── harf çizici ──────────────────────────────────────────────────────────
@njit(fastmath=True, cache=True)
def harf_bas(buf, M, gi, x, y, boy, aç, cr, cg, cb, a, topla):
    """M[gi] maskesini (x, y) merkezine, boy (em pikseli) ve aç dönüşüyle basar."""
    h, w = M.shape[1], M.shape[2]
    s = 60. / max(boy, 1.)
    c, sn = math.cos(aç) * s, math.sin(aç) * s
    R = int(.95 * boy) + 2
    Y, X = buf.shape[0], buf.shape[1]
    ix, iy = int(math.floor(x)), int(math.floor(y))
    n = 1 if s < 1.6 else (2 if s < 3.2 else 4)
    for j in range(max(iy - R, 0), min(iy + R + 1, Y)):
        for i in range(max(ix - R, 0), min(ix + R + 1, X)):
            v = 0.
            for q in range(n * n):
                dx, dy = i + (q % n + .5) / n - x, j + (q // n + .5) / n - y
                u = dx * c + dy * sn + w / 2 - .5
                t = -dx * sn + dy * c + h / 2 - .5
                if 0 <= u < w - 1 and 0 <= t < h - 1:
                    a0, b0 = int(u), int(t)
                    f, g = u - a0, t - b0
                    v += (M[gi, b0, a0] * (1 - f) + M[gi, b0, a0 + 1] * f) * (1 - g) + (M[gi, b0 + 1, a0] * (1 - f) + M[gi, b0 + 1, a0 + 1] * f) * g
            v *= a / (n * n)
            if v <= 0: continue
            if topla:
                buf[j, i, 0] += cr * v; buf[j, i, 1] += cg * v; buf[j, i, 2] += cb * v
            else:
                buf[j, i, 0] += (cr - buf[j, i, 0]) * v; buf[j, i, 1] += (cg - buf[j, i, 1]) * v; buf[j, i, 2] += (cb - buf[j, i, 2]) * v


@njit(fastmath=True, cache=True)
def isik_bas(buf, x, y, r, cr, cg, cb):
    R = int(r * 3) + 2
    for j in range(max(int(y) - R, 0), min(int(y) + R + 1, buf.shape[0])):
        for i in range(max(int(x) - R, 0), min(int(x) + R + 1, buf.shape[1])):
            d = ((i + .5 - x) ** 2 + (j + .5 - y) ** 2) / (r * r)
            if d < 9:
                w = math.exp(-d)
                buf[j, i, 0] += cr * w; buf[j, i, 1] += cg * w; buf[j, i, 2] += cb * w


@njit(fastmath=True, cache=True)
def çubuk_bas(buf, x0, y0, x1, y1, r0, r1, c0, c1, c2, a0, a1):
    """Işıklı ince çubuk: iki uçta farklı kalınlık ve parlaklık"""
    R = max(r0, r1) * 3 + 2
    dx, dy = x1 - x0, y1 - y0
    L = dx * dx + dy * dy + 1e-6
    for j in range(max(int(min(y0, y1) - R), 0), min(int(max(y0, y1) + R) + 1, buf.shape[0])):
        for i in range(max(int(min(x0, x1) - R), 0), min(int(max(x0, x1) + R) + 1, buf.shape[1])):
            px, py = i + .5 - x0, j + .5 - y0
            t = min(max((px * dx + py * dy) / L, 0.), 1.)
            d = (px - t * dx) ** 2 + (py - t * dy) ** 2
            r = r0 + (r1 - r0) * t
            q = d / (r * r)
            if q < 9:
                w = math.exp(-q) * (a0 + (a1 - a0) * t)
                buf[j, i, 0] += c0 * w; buf[j, i, 1] += c1 * w; buf[j, i, 2] += c2 * w
