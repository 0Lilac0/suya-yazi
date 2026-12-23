"""goruntu - bir t anının karesini kurar."""
import hashlib
import math
import os
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from PIL import Image
import desen, harf, sahne, silet
from desen import BOYA, ALTIN, işlemler, pişir
from cicek import laleler, yum
from tekne import olaylar, DÖNGÜ
from ucus import Uçuş

W, H = 1080, 1920
SON = 1500                       # sahnenin çizildiği son satır; altı kod paneli
Z = {tür: t for t, tür, s, d in reversed(olaylar)}      # her türün ilk anı

# ── kamera ───────────────────────────────────────────────────────────────
KAM = np.array([
    # t     tx   ty    tz   uzak  eğim  yaw
    (0.00, 0, .17, 0, 2.05, 13.0, 0),
    (0.80, 0, .10, 0, 2.05, 18.0, 0),
    (1.60, 0, .04, 0, 2.60, 52.0, 1),
    (2.60, 0, 0, 0, 3.25, 82.0, 2),
    (4.40, 0, 0, 0, 3.36, 88.0, 5),
    (6.20, 0, 0, 0, 3.30, 87.0, -4),
    (7.60, 0, 0, 0, 3.05, 84.0, -7),
    (8.30, 0, .02, 0, 2.90, 70.0, -8),
    (9.10, 0, .34, 0, 2.45, 38.0, -7),
    (9.90, 0, .66, 0, 2.35, 17.0, -4),
    (10.80, 0, .74, 0, 3.25, 9.5, -1),
    (11.80, 0, .74, 0, 4.45, 7.2, 1),
    (14.00, 0, .74, 0, 4.20, 6.8, 3),
    (15.20, 0, .66, 0, 3.20, 8.5, 2),
    (16.60, 0, .26, 0, 2.30, 11.5, 0),
    (18.00, 0, .17, 0, 2.05, 13.0, 0),
])


def _yol():
    n = 4500
    t = np.arange(n) * DÖNGÜ / n
    k = np.concatenate([np.column_stack([KAM[-4:-1, 0] - DÖNGÜ, KAM[-4:-1, 1:]]), KAM[:-1],
                        np.column_stack([KAM[:4, 0] + DÖNGÜ, KAM[:4, 1:]])])
    y = PchipInterpolator(k[:, 0], k[:, 1:])(t)
    return gaussian_filter1d(y, .20 * n / DÖNGÜ, axis=0, mode="wrap")


YOL = _yol()


def kamera(t):
    x = (t % DÖNGÜ) / DÖNGÜ * len(YOL)
    i = int(x); a = x - i
    tx, ty, tz, d, e, yaw = YOL[i % len(YOL)] * (1 - a) + YOL[(i + 1) % len(YOL)] * a
    e, yaw = math.radians(e), math.radians(yaw)
    fh = np.array([math.sin(yaw), 0, math.cos(yaw)])
    ile = fh * math.cos(e) - np.array([0, math.sin(e), 0])
    üst = fh * math.sin(e) + np.array([0, math.cos(e), 0])
    sağ = np.array([math.cos(yaw), 0, -math.sin(yaw)])
    return np.stack([np.array([tx, ty, tz]) - ile * d, sağ, üst, ile])


# ── sahnenin zamanlaması ─────────────────────────────────────────────────
def ara(t, a, b):
    return float(yum(t, a, b))


def geceler(t):
    """Dünyanın ışığı: ebru yapılırken karanlık, lale kalkınca şehir belirir."""
    return ara(t, 9.2, 11.4) * (1 - ara(t, 14.5, 16.3))


def ufuk_ışığı(t):
    """Açılışın karanlığında suyu gökten ayıran belli belirsiz ışık"""
    return 1 - ara(t, .9, 2.2) if t < 9 else ara(t, 15.2, 17.2)


def bahçe_yeri():
    r = np.random.default_rng(12)
    P = []
    dene = 0
    while len(P) < 230 and dene < 60000:
        dene += 1
        z = -1.5 + 17.5 * r.random() ** 1.55
        x = r.uniform(-1, 1) * (1.5 + (z + 4.4) * .36)
        R = math.hypot(x, z)
        if R < 1.22 or (abs(x) < .70 + .10 * z and z < 3.4) or (z < -.2 and abs(x) < 1.05):
            continue
        en = .62 + .055 * max(z, 0)
        if all((x - a) ** 2 + (z - b) ** 2 > en * en for a, b in P):
            P.append((x, z))
    return np.array(P)


BAHÇE = bahçe_yeri()
_r = np.random.default_rng(5)
B_BOY = _r.uniform(.52, .80, len(BAHÇE))
B_DÖN = _r.uniform(0, math.pi / 3, len(BAHÇE))
B_AÇ = _r.uniform(.0, .9, len(BAHÇE))
B_SAP = _r.uniform(.42, .62, len(BAHÇE))
B_T = 9.45 + .155 * np.hypot(BAHÇE[:, 0], BAHÇE[:, 1]) + _r.uniform(-.12, .12, len(BAHÇE))


B_TABAN = BOYA[_r.choice([0, 0, 0, 1, 2, 3, 3, 5], len(BAHÇE)), 1] * .55


def _katla(c):
    """Desen dışındaki laleler rengini desenin aynasından alır."""
    q = np.abs((c + 1.15) % 4.6 - 2.3) - 1.15
    return q


def sakla(ad, f):
    """Ağır ön hesapları diskte tutar (kaynak değişince kendiliğinden yenilenir)."""
    kay = "".join(open(p, encoding="utf8").read() for p in ("ebru.py", "tekne.py", "desen.py"))
    yol = f".onbellek/{hashlib.md5((kay + ad).encode()).hexdigest()}.npy"
    if not os.path.exists(yol):
        os.makedirs(".onbellek", exist_ok=True)
        geçici = f"{yol}.{os.getpid()}.npy"
        np.save(geçici, f())
        os.replace(geçici, yol)
    return np.load(yol, mmap_mode="r")


class Sahne:
    def __init__(s, ölçek=1.0, ss=2, ek=12, eşik=.07):
        s.ö, s.ss, s.ek, s.eşik = ölçek, ss, ek, eşik
        s.G, s.Y = int(W * ölçek * ss), int(SON * ölçek * ss)
        s.f = sahne.F * s.G
        s.cx, s.cy = sahne.MERKEZ[0] * s.G, sahne.MERKEZ[1] * H * ölçek * ss
        s.DOKU, s.ort = desen.yazı_dokusu()
        op = işlemler(Z["lale"] - 1e-4)
        N = int(2300 * min(ölçek * ss / 2 + .25, 1))
        s.kalıp_h = np.array(sakla(f"h{N}", lambda: pişir(op, len(op), N, -1., 1., BOYA, ALTIN, s.DOKU, s.ort)))
        s.kalıp_b = np.array(sakla("b1500", lambda: pişir(op, len(op), 1500, -2., 2., BOYA, ALTIN, s.DOKU, s.ort)))
        s.kalıp = {"h": (s.kalıp_h, -1., 2 / N)}
        for q, k in (("b0", 1), ("b1", 3), ("b2", 10)):
            m = s.kalıp_b.reshape(1500 // k, k, 1500 // k, k, 5).mean((1, 3)).astype(np.float32)
            s.kalıp[q] = (m, -2., 4 / len(m))
        s.g = 1836 * ölçek * ss * .85
        s.SIL = silet.çiz(s.g)
        s.kandil = silet.kandiller("merhaba dünya")
        r = np.random.default_rng(1)
        SW = []
        for n in range(13):
            uzun = n < 7
            a = r.uniform(0, 2 * math.pi) if uzun else r.normal(math.pi / 2, .55)      # kısa dalgalar kameraya doğru
            lam = r.uniform(.16, .95) if uzun else r.uniform(.045, .13)
            k = 2 * math.pi / lam
            SW.append((k * math.cos(a), k * math.sin(a), r.uniform(0, 6.28), (.010 if uzun else .0135) * lam ** .5 / k,
                       40. if uzun else 26 * lam + .6, r.integers(4, 11) * r.choice([-1, 1]) * (1 if uzun else 2)))
        s.SW = np.array(SW)
        s.IŞIK = np.array([-.45, .72, .53])
        s.uçuş = Uçuş(s, BAHÇE, B_BOY, B_SAP, B_TABAN)

    def izdüşüm(s, P, C):
        d = P - C[0]
        z = d @ C[3]
        zz = np.maximum(z, 1e-3)
        return np.stack([s.cx + s.f * (d @ C[1]) / zz, s.cy - s.f * (d @ C[2]) / zz, z], -1)

    def çiçekler(s, t):
        """(köşeler, üçgenler, doku) listesi: önce bahçe, sonra baş lale"""
        L = []
        çöz = ara(t, 13.9, 15.3)
        # bahçe
        yaş = t - B_T
        var = (yaş > 0) & (t < 16.2)
        if var.any():
            i = np.where(var)[0]
            a = yaş[i]
            c = BAHÇE[i]
            k = yum(a, .05, .95)
            sap = B_SAP[i] * yum(a, .25, 1.25)
            uz = np.hypot(c[:, 0] - 0, c[:, 1] + 4.2)
            ç = np.clip(yum(t, 13.95, 15.0) * np.ones(len(i)) + .02 * (uz < 3), 0, 1) if t > 13.95 else np.zeros(len(i))
            for lo, hi, ns, nu, q in ((0, 6, 18, 9, "b0"), (6, 9.5, 12, 7, "b1"), (9.5, 99, 8, 5, "b2")):
                m = (uz >= lo) & (uz < hi)
                if m.any():
                    j = i[m]
                    L.append((*laleler(c[m], B_BOY[j], k[m], sap[m], B_DÖN[j], B_AÇ[j] * yum(a[m], .9, 2.), ç[m],
                                       yum(a[m], 0, .25), 1.25 * yum(a[m], .1, 1.2), _katla(c[m]) * .8, t, ns, nu,
                                       büyü=.35 + .65 * yum(a[m], 0, .8), taban=B_TABAN[j], ölç=.5), q))
        # baş lale
        if 7.94 <= t < 15.4:                               # altın kontur, vuruşla birlikte çizilir
            k = ara(t, 8.0, 9.75)
            sap = .62 * ara(t, 8.55, 10.3)
            aç = .75 * ara(t, 9.7, 11.6)
            par = 1.1 * ara(t, 8.1, 9.8)
            o = np.ones(1)
            L.append((*laleler(np.zeros((1, 2)), o, k * o, sap * o, 0 * o, aç * o, çöz * o, ara(t, 7.94, 8.10) * o, par * o, np.zeros((1, 2)), t, 64, 25, taban=BOYA[0, 1][None] * .55), "h"))
        return L

    def halkalar(s, t):
        L = []
        for t0, tür, sat, d in olaylar:
            τ = t - t0
            if tür == "damla" and 0 < τ < 2.6:
                g = (.30 if abs(d[0]) > 1e-9 or t0 < 1 else .12) * (d[1] / .42)
                L.append((d[0].real, d[0].imag, .75 * τ + .02, g * math.exp(-1.9 * τ), .085 + .05 * τ, 46))
            if tür == "bahçe" and 0 < τ + .35 < 4:
                L.append((0, 0, 5.5 * (τ + .35), .22 * math.exp(-.9 * τ), .22, 18))
        return np.array(L).reshape(-1, 6)

    def mahya(s, t):
        K = np.zeros((*s.SIL.shape[:2], 3), np.float32)
        a = (t - Z["mahya"]) / 1.25
        if a <= 0 or t > 15.4:
            return K
        n, w = K.shape[:2]
        rr = s.g * .00150
        q = int(rr * 3.2) + 2
        yy, xx = np.mgrid[0:2 * q, 0:2 * q]
        sön = 1 - ara(t, 14.0, 14.9)
        def nokta(az, el, p):
            x, y = w / 2 + az * s.g, n - el * s.g
            x0, y0 = int(x) - q, int(y) - q
            d2 = (xx + x0 + .5 - x) ** 2 + (yy + y0 + .5 - y) ** 2
            v = np.exp(-d2 / (rr * rr)) * 2.6 + np.exp(-d2 / (rr * rr * 6)) * .16
            for c, m in enumerate((1.0, .60, .20)):
                K[y0:y0 + 2 * q, x0:x0 + 2 * q, c] += (v * p * m).astype(np.float32)
        for i, (az, el, u) in enumerate(s.kandil):
            y = a - u
            if y > 0:
                p = (1 + 1.2 * math.exp(-y * 14)) * (.86 + .14 * math.sin(t * 2 * math.pi * (1 + i % 3) / 1.5 + i * 2.4))
                nokta(az, el, p * sön)
        if a > 1 and math.sin((a - 1) * 1.25 * 2 * math.pi / .9) >= -.05:
            for az, el in silet.imleç("merhaba dünya"):
                nokta(az, el, .9 * sön)
        return K

    def hdr(s, t):
        """Sahnenin doğrusal ışık değerleri (ss kadar büyük)"""
        C = kamera(t)
        gc = geceler(t)
        yan = np.zeros((s.Y, s.G, 4), np.float32)
        buf = np.zeros((s.Y, s.G, 4), np.float32)
        SIS = np.array([.0009, .0014, .0042]) + gc * np.array(sahne.SİS_R)
        ç = s.çiçekler(t)
        kes = 1.6 * math.exp(-((t - 8.12) / .16) ** 2)      # iğne, yaprakların kenarını altınla keser
        px = 1 / s.f
        hazır = []
        for A, T, hangi in ç:
            P = A[:, 7:10]
            S = s.izdüşüm(P, C)
            uz = np.linalg.norm(P[T].mean(1) - C[0], axis=1)
            hazır.append((A, T, S, np.argsort(-uz), hangi))
        # yansıma: aynı geometri, y ters
        Ca = C[0] * [1, -1, 1]
        for A, T, S, sıra, hangi in hazır:
            S2 = s.izdüşüm(A[:, 7:10] * [1, -1, 1], C)
            uz = np.linalg.norm(A[:, 7:10][T].mean(1) - Ca, axis=1)
            tex, x0, dx = s.kalıp[hangi]
            sahne.üçgenler(yan, S2, A, T, np.argsort(-uz), len(T), tex, x0, dx, Ca, SIS, 12.5, px, s.IŞIK, kes if hangi == "h" else 0., s.ss)
        b = s.uçuş.boncuk_durumu(t)
        if b:
            q = s.izdüşüm(np.array([[0, -b[0], 0]]), C)[0]
            harf.isik_bas(yan, q[0], q[1], s.f * b[1] / q[2] * 2.2, .16, .014, .022)
            s.uçuş.boncuk(yan, t, *b, lambda p: s.izdüşüm(np.array([p], float), C)[0], s.f, -1.)
        op = işlemler(t) if t < 12 else np.zeros((0, 7))
        SW = s.SW.copy(); SW[:, 2] += 2 * math.pi * SW[:, 5] * t / DÖNGÜ
        dalga = max(.35, 1 - .65 * (ara(t, 1.2, 2.4) - ara(t, 8.6, 10.2)))
        SW[:, 3] *= dalga
        HL = s.halkalar(t)
        su = np.zeros((s.Y, s.G, 3), np.float32)
        sil0, silv, sils = (t - 8.02) * 2.1, 1.35, 1.0
        sahne.su_çiz(su, s.G, s.Y, C, op, len(op), HL, len(HL), yan, bool(hazır or b), s.SIL, s.mahya(t), gc, silet.AZ, silet.EL,
                     BOYA, ALTIN, s.DOKU, s.ort, 1.0, max(sil0, 0), silv if t > 8.02 else 0., sils, SW, len(SW), s.cx, s.cy, 42., ufuk_ışığı(t), s.ss, s.ek, s.eşik)
        for A, T, S, sıra, hangi in hazır:
            tex, x0, dx = s.kalıp[hangi]
            sahne.üçgenler(buf, S, A, T, sıra, len(T), tex, x0, dx, C[0], SIS, 12.5, px, s.IŞIK, kes if hangi == "h" else 0., s.ss)
        su = su * (1 - buf[..., 3:]) + buf[..., :3]
        return su

    def kare(s, t):
        """Bitmiş kare: 1920x1080, 0-1 sRGB"""
        t = t % DÖNGÜ
        x = s.hdr(t)
        n = s.ss
        x = x.reshape(x.shape[0] // n, n, x.shape[1] // n, n, 3).mean((1, 3))
        if s.ö < 1:                                            # önizleme: sahne küçük, yazılar tam boy
            j = np.minimum((np.arange(SON) * s.ö).astype(int), x.shape[0] - 1); i = np.minimum((np.arange(W) * s.ö).astype(int), x.shape[1] - 1)
            x = x[j][:, i]
        y = np.zeros((H, W, 3), np.float32)
        sön = 1 - yum(np.arange(SON), 1270, 1480)
        y[:SON] = x * sön[:, None, None]
        C = kamera(t)
        def proj(P, C):
            d = np.atleast_2d(P) - C[0]
            z = d @ C[3]; zz = np.maximum(z, 1e-3); f = sahne.F * W
            return np.stack([W / 2 + f * (d @ C[1]) / zz, sahne.MERKEZ[1] * H - f * (d @ C[2]) / zz, z], -1)
        s.uçuş.hdr(y, t, C, proj)
        img = son_işlem(y).astype(np.float32)
        u, p = harf.panel(img, t)
        sat = lambda q: np.interp(q, np.arange(1330, H) + .5, u * p)
        s.uçuş.laleden_koda(img, t, C, proj, sat)
        s.uçuş.koddan_suya(img, t, C, proj)
        return np.clip(img, 0, 1)


def ton(x):
    y = (x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14)
    y = np.clip(y, 0, 1)
    return np.where(y <= .0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - .055)


_kv = (np.arange(H) / SON)[:, None, None]; _ku = (np.arange(W) / W - .5)[None, :, None]
KARART = (1 - .55 * np.clip((_ku * 1.25) ** 2 + ((_kv - .47) * 1.15) ** 2, 0, 1)).astype(np.float32)


def son_işlem(x):
    """Işıma, köşe karartma, ton eğrisi"""
    k = 4
    kü = x.reshape(H // k, k, W // k, k, 3).mean((1, 3))
    par = np.maximum(kü - .02, 0)
    ış = np.zeros_like(kü)
    for r, w in ((10, .16), (28, .13), (80, .11)):
        ış += gaussian_filter(par, (r / k, r / k, 0), truncate=3) * w
    ince = gaussian_filter(np.maximum(x - .25, 0), (2.6, 2.6, 0), truncate=3) * .30
    im = [np.asarray(Image.fromarray(ış[..., c]).resize((W, H), Image.BICUBIC)) for c in range(3)]
    return ton((x + np.stack(im, -1) + ince) * KARART * 1.30)
