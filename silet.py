"""silet - İstanbul silüeti ve minareler arasındaki mahya."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from desen import lin
from sahne import SİS_R

AZ, EL = math.radians(36), .34          # doku ufkun ±36°'sini, tan(yükseklik) .34'ünü kaplar
MIN = .104                              # minarelerin orta çizgiden uzaklığı (radyan)

PUNTO = {
    "m": ("00000", "00000", "11010", "10101", "10101", "10101", "10101"),
    "e": ("00000", "00000", "01110", "10001", "11111", "10000", "01110"),
    "r": ("00000", "00000", "10110", "11001", "10000", "10000", "10000"),
    "h": ("10000", "10000", "10110", "11001", "10001", "10001", "10001"),
    "a": ("00000", "00000", "01110", "00001", "01111", "10001", "01111"),
    "b": ("10000", "10000", "11110", "10001", "10001", "10001", "11110"),
    "d": ("00001", "00001", "01111", "10001", "10001", "10001", "01111"),
    "ü": ("01010", "00000", "10001", "10001", "10001", "10011", "01101"),
    "n": ("00000", "00000", "10110", "11001", "10001", "10001", "10001"),
    "y": ("00000", "10001", "10001", "10001", "01111", "00001", "01110"),
}


def çiz(g):
    """Silüet: RGBA (doğrusal, ön-çarpımlı). g: piksel/radyan"""
    ss = 2
    G, Y = int(2 * AZ * g) * ss, int(EL * g) * ss
    k = g * ss
    im = Image.new("L", (G, Y), 0)
    d = ImageDraw.Draw(im)
    X = lambda a: G / 2 + a * k
    Yy = lambda e: Y - e * k
    rng = np.random.default_rng(3)

    def dik(a0, a1, e0, e1): d.rectangle([X(a0), Yy(e1), X(a1), Yy(e0)], fill=255)
    def kubbe(a, r, e, basık=.86, alem=True):
        d.pieslice([X(a - r), Yy(e + r * basık), X(a + r), Yy(e - r * basık)], 180, 360, fill=255)
        if alem:
            d.line([X(a), Yy(e + r * basık), X(a), Yy(e + r * basık + .008 + r * .12)], fill=255, width=max(int(k * .0011), 1))
            q = k * .0016
            d.ellipse([X(a) - q, Yy(e + r * basık + .004) - q, X(a) + q, Yy(e + r * basık + .004) + q], fill=255)
    def minare(a, h, w=.0042, şerefe=2):
        dik(a - w * 1.35, a + w * 1.35, 0, h * .30)
        d.polygon([(X(a - w * 1.0), Yy(h * .30)), (X(a + w * 1.0), Yy(h * .30)), (X(a + w * .72), Yy(h * .84)), (X(a - w * .72), Yy(h * .84))], fill=255)
        for i in range(şerefe):
            e = h * (.80 - .20 * i)
            d.polygon([(X(a - w * .8), Yy(e - .0045)), (X(a + w * .8), Yy(e - .0045)), (X(a + w * 1.7), Yy(e)), (X(a - w * 1.7), Yy(e))], fill=255)
            dik(a - w * 1.7, a + w * 1.7, e, e + .0022)
        d.polygon([(X(a - w * .86), Yy(h * .84)), (X(a + w * .86), Yy(h * .84)), (X(a), Yy(h * .985))], fill=255)
        d.line([X(a), Yy(h * .98), X(a), Yy(h * 1.03)], fill=255, width=max(int(k * .0009), 1))

    # tepeler ve evler
    xs = np.linspace(-AZ, AZ, 700)
    tepe = .017 + .010 * np.exp(-(xs / .16) ** 2) + .006 * np.sin(xs * 9 + 1) + .004 * np.sin(xs * 23) + .010 * np.exp(-((xs + .34) / .12) ** 2)
    d.polygon([(X(-AZ), Y)] + [(X(a), Yy(e)) for a, e in zip(xs, tepe)] + [(X(AZ), Y)], fill=255)
    pencere = []
    for i in range(330):
        a = rng.uniform(-AZ, AZ)
        e = float(np.interp(a, xs, tepe))
        w, h = rng.uniform(.005, .013), rng.uniform(.004, .013)
        if abs(a) < .125: h *= .5
        dik(a - w / 2, a + w / 2, 0, e + h)
        if rng.random() < .55: d.polygon([(X(a - w * .6), Yy(e + h)), (X(a + w * .6), Yy(e + h)), (X(a), Yy(e + h + w * .38))], fill=255)
        if rng.random() < .42:
            pencere.append((a + rng.uniform(-w, w) * .4, rng.uniform(.006, e + h * .7), rng.uniform(.2, 1) ** 2.2))
    # cami: ana kubbe, yarım kubbeler, dört minare
    dik(-.080, .080, 0, .034); dik(-.058, .058, 0, .043); dik(-.044, .044, 0, .053)
    kubbe(0, .0385, .053, .82)
    for s in (-1, 1):
        kubbe(s * .041, .0225, .042, .80, False); kubbe(s * .066, .0125, .034); kubbe(s * .086, .0095, .027)
        dik(s * .049 - .0045, s * .049 + .0045, .03, .062); kubbe(s * .049, .0052, .062, 1.0)
        minare(s * MIN, .196, .0046, 3)
        minare(s * .072, .132, .0036, 2)
    for i in range(-6, 7): kubbe(i * .0145, .0062, .0335 if abs(i) > 4 else .042, .9, False)
    # Galata
    a = -.232
    dik(a - .0165, a + .0165, 0, .083); dik(a - .0195, a + .0195, .083, .088); dik(a - .0150, a + .0150, .088, .099)
    d.polygon([(X(a - .0185), Yy(.099)), (X(a + .0185), Yy(.099)), (X(a), Yy(.139))], fill=255)
    d.line([X(a), Yy(.139), X(a), Yy(.150)], fill=255, width=max(int(k * .001), 1))
    # Kız Kulesi
    a = .236
    d.polygon([(X(a - .034), Yy(0)), (X(a + .034), Yy(0)), (X(a + .026), Yy(.007)), (X(a - .026), Yy(.007))], fill=255)
    dik(a - .021, a + .021, 0, .020); d.polygon([(X(a - .024), Yy(.020)), (X(a + .024), Yy(.020)), (X(a + .013), Yy(.029)), (X(a - .013), Yy(.029))], fill=255)
    dik(a - .0085, a + .0085, .020, .058); dik(a - .0105, a + .0105, .050, .053)
    kubbe(a, .0082, .058, 1.1); d.line([X(a), Yy(.066), X(a), Yy(.088)], fill=255, width=max(int(k * .001), 1))
    # uzak kubbeler
    for a, r, e in ((-.135, .010, .030), (-.330, .017, .042), (.160, .012, .026), (.345, .016, .030)):
        kubbe(a, r, e)
    minare(-.352, .098, .0032, 1); minare(-.308, .098, .0032, 1); minare(.366, .080, .0030, 1); minare(.149, .070, .0026, 1)

    m = np.asarray(im.resize((G // ss, Y // ss), Image.LANCZOS), np.float32) / 255
    n, w = m.shape
    e = (np.arange(n)[::-1] + .5) / g
    sis = np.exp(-(e / .030) ** 1.2)[:, None]                    # ayakları siste kaybolur
    üst, alt = lin("#03060f"), np.array(SİS_R)
    out = np.zeros((n, w, 4), np.float32)
    for c in range(3):
        out[..., c] = m * (üst[c] * (1 - sis) + alt[c] * sis)
    # kenar ışığı: arkadaki şehir parıltısı kubbeleri sıyırır
    iç = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(g * .0016)), np.float32) / 255
    kn = np.clip(m - iç, 0, 1) * 1.0
    for c, v in enumerate((.050, .066, .105)):
        out[..., c] += kn * v
    out[..., 3] = m
    # mahyanın ipleri: iki minare arasında hafifçe sarkar
    aa = np.linspace(-MIN, MIN, int(2 * MIN * g * 2))
    for e0 in (.1735 + .0042, .1735 - .0435 + .0042):
        x, y = (w / 2 + aa * g).astype(int), n - (e0 + .0085 * (aa / MIN) ** 2) * g
        y0 = np.floor(y - .5).astype(int); f = y - .5 - y0
        for dy, p in ((0, 1 - f), (1, f)):
            for c, v in enumerate((.020, .022, .030)):
                out[y0 + dy, x, c] = np.maximum(out[y0 + dy, x, c], v * p)
            out[y0 + dy, x, 3] = np.maximum(out[y0 + dy, x, 3], .75 * p)
    # pencereler
    def ışık(a, e, r, renk):
        x, y = w / 2 + a * g, n - e * g
        q = int(r * 4) + 2
        x0, y0 = int(x) - q, int(y) - q
        if x0 < 0 or y0 < 0 or x0 + 2 * q >= w or y0 + 2 * q >= n: return
        yy, xx = np.mgrid[y0:y0 + 2 * q, x0:x0 + 2 * q]
        s = np.exp(-((xx + .5 - x) ** 2 + (yy + .5 - y) ** 2) / (r * r))
        for c in range(3): out[y0:y0 + 2 * q, x0:x0 + 2 * q, c] += s * renk[c]
    for a, e, p in pencere: ışık(a, e, g * (.0007 + .0005 * p), (.60 * p, .33 * p, .11 * p))
    for i in range(-4, 5): ışık(i * .0092, .0555, g * .0010, (.34, .19, .06))
    for i in range(-6, 7): ışık(i * .0105, .026, g * .0011, (.26, .14, .045))
    for s in (-1, 1):
        for q in range(3): ışık(s * MIN, .196 * (.80 - .2 * q) + .003, g * .0021, (.62, .36, .12))
    for q in range(4): ışık(-.232 + (q - 1.5) * .0072, .092, g * .0016, (.6, .34, .11))
    ışık(.236, .054, g * .0022, (.95, .55, .19)); ışık(.236, .012, g * .0018, (.5, .28, .09))
    return out


def kandiller(yazı):
    """Mahya ampulleri: (az, el, sıra). İp minarelerden sarkar, harfler ipten iner."""
    L = []
    sat = yazı.split(" ")
    p = .00438
    tepe = .1735
    n = 0
    top = sum(len(s) for s in sat)
    for r, s in enumerate(sat):
        gen = (len(s) * 6 - 1) * p
        for i, ch in enumerate(s):
            for y, q in enumerate(PUNTO[ch]):
                for x, v in enumerate(q):
                    if v == "1":
                        a = -gen / 2 + (i * 6 + x) * p
                        L.append((a, tepe - r * .0435 - y * p + .0085 * (a / MIN) ** 2, (n + x / 6) / top))
            n += 1
    return np.array(L)


def imleç(yazı):
    """yazının sonunda yanıp sönen terminal imleci"""
    s = yazı.split(" ")[-1]
    p = .00438
    a = -(len(s) * 6 - 1) * p / 2 + len(s) * 6 * p
    return np.array([(a + x * p, .1735 - .0435 - y * p + .0085 * (a / MIN) ** 2) for y in range(7) for x in range(3)])
