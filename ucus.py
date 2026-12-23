"""ucus - harflerin yolculuğu: koddan suya, laleden koda. Ayrıca iğneler ve damlalar."""
import math
import numpy as np
from numba import njit
import sahne
from cicek import laleler, yum
from desen import BOYA, _serpinti, yuvalar, yumuşak
from harf import (M2, NO, HARFLER, satırlar, RENKLER, hx, BOYA_RENK, BOYA_NO, harf_yeri, harf_bas, isik_bas, çubuk_bas, OTUR,
                  SOL, EN, TEPE, ARA)
from tekne import olaylar, DÖNGÜ

HAVA = np.array([0, .43, 0.])            # damlanın asılı durduğu yer
BIRAK = .36                              # bırakıldığı an
Rb = .105
İLK_T = next(t for t, tür, *_ in olaylar if tür == "damla")
_r = np.random.default_rng(21)
lin1 = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def _çöz_anı(nn):
    """sahne.üçgenler'deki çözülme eşiğinin tersi: o nokta ne zaman yok olur?"""
    ç = np.clip((nn + .17) / 1.35, 0, 1)
    x = np.linspace(0, 1, 400)
    return 13.9 + 1.4 * np.interp(ç, x * x * (3 - 2 * x), x)


class Uçuş:
    def __init__(s, sh, BAHÇE, B_BOY, B_SAP, B_TABAN):
        o = np.ones(1)
        A, T = laleler(np.zeros((1, 2)), o, o, .62 * o, 0 * o, .75 * o, 0 * o, o, o, np.zeros((1, 2)), 14.2, 64, 25)
        yap = A[T[:, 0], 16] < .5
        T = T[yap]
        P = A[:, 7:10]
        al = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
        def seç(n):
            i = _r.choice(len(T), n, p=al / al.sum())
            u, v = _r.random(n), _r.random(n)
            q = u + v > 1; u[q], v[q] = 1 - u[q], 1 - v[q]
            w = np.stack([1 - u - v, u, v], 1)
            Q = np.einsum("nk,nkc->nc", w, A[T[i]])
            nn = np.array([sahne.gürültü(a * 3.1 + b, c * 3.1) for a, b, c in zip(Q[:, 0], Q[:, 3], Q[:, 1])]) * .55 + .45 * (1 - Q[:, 3])
            tex, x0, dx = sh.kalıp["h"]
            c = np.array([sahne.doku_oku(tex, x0, dx, a, b)[:3] for a, b in zip(Q[:, 0], Q[:, 1])])
            return Q[:, 7:10], _çöz_anı(nn), c
        # P: panele yağıp kodu yazacak harfler
        s.hedef = [(r, c, satırlar[r][c]) for r in range(12) for c in range(len(satırlar[r])) if satırlar[r][c] != " "]
        n = len(s.hedef)
        p, td, c = seç(n)
        sıra = np.argsort(td)
        s.Pp, s.Ptd, s.Pc = p[sıra], td[sıra], c[sıra]
        s.Ptl = 15.72 + 1.18 * (np.arange(n) / n) ** .92 + _r.uniform(-.05, .05, n)
        s.Pts = np.maximum(s.Ptd + .06, s.Ptl - _r.uniform(1.0, 1.35, n))
        s.Pyay = _r.normal(0, 1, (n, 2)); s.Pdön = _r.uniform(-5, 5, n)
        s.Prenk = np.array([hx(RENKLER[r][c]) for r, c, _ in s.hedef])
        s.Pg = np.array([NO[h] for *_, h in s.hedef])
        # D: tek damlada toplanacak harfler
        n = 300
        s.Dp, s.Dtd, s.Dc = seç(n)
        s.Dts = s.Dtd + _r.uniform(.15, .75, n); s.Dsü = np.minimum(_r.uniform(1.15, 1.7, n), 17.35 - s.Dts)
        s.Dφ = _r.uniform(0, 6.28, n); s.Dg = _r.integers(0, len(HARFLER), n); s.Dw = _r.uniform(3, 6, n)
        # S: suya dönen harfler ve kıvılcımlar
        n = 1500
        s.Sp, s.Std, s.Sc = seç(n)
        yakın = np.argsort(np.hypot(BAHÇE[:, 0], BAHÇE[:, 1] + 4.2))[:150]
        m = 26
        i = np.repeat(yakın, m)
        a = _r.uniform(0, 6.28, len(i)); h = _r.random(len(i))
        R = .20 * B_BOY[i] * (.6 + .6 * h)
        Q = np.stack([BAHÇE[i, 0] + R * np.cos(a), B_SAP[i] + .74 * B_BOY[i] * h, BAHÇE[i, 1] + R * np.sin(a)], 1)
        s.Sp = np.concatenate([s.Sp, Q])
        s.Std = np.concatenate([s.Std, 14.0 + .95 * (1 - h) + _r.uniform(-.1, .15, len(i))])
        s.Sc = np.concatenate([s.Sc, B_TABAN[i] * 2.4 + .03])
        n = len(s.Sp)
        a = _r.uniform(0, 6.28, n)
        s.Sv = np.stack([.30 * np.cos(a), _r.uniform(.12, .55, n), .30 * np.sin(a)], 1) * _r.uniform(.5, 1.2, (n, 1))
        s.Sö = _r.uniform(.9, 1.7, n); s.Sφ = _r.uniform(0, 6.28, (n, 3)); s.Sw = _r.uniform(-4, 4, n)
        s.Sg = np.where(_r.random(n) < .55, _r.integers(0, len(HARFLER), n), -1)
        # havada süzülen toz
        n = 90
        s.Tp = np.stack([_r.uniform(-1.6, 1.6, n), _r.uniform(.08, 1.9, n), _r.uniform(-1.7, 2.6, n)], 1)
        s.Tn = _r.integers(1, 4, (n, 3)) * _r.choice([-1, 1], (n, 3)); s.Tφ = _r.uniform(0, 6.28, (n, 3))
        s.Tg = np.where(_r.random(n) < .5, _r.integers(0, len(HARFLER), n), -1)
        # boncuğun içindeki harfler
        n = 26
        i = np.arange(n) + .5
        θ, z = math.pi * (1 + 5 ** .5) * i, 1 - 2 * i / n
        s.Bp = np.stack([np.sqrt(1 - z * z) * np.cos(θ), z, np.sqrt(1 - z * z) * np.sin(θ)], 1) * np.where(np.arange(n) % 3 == 0, .34, .66)[:, None]
        s.Bg = _r.integers(0, len(HARFLER), n)
        s.sat_harf = {}
        for t0, tür, sat, d in olaylar:
            if tür == "damla":
                s.sat_harf[t0] = [(c, NO[ch]) for c, ch in enumerate(satırlar[sat - 1]) if ch != " "]

    # ── boncuk (ilk damla) ───────────────────────────────────────────────
    def boncuk_durumu(s, t):
        """(yükseklik, yarıçap, uzama) ya da None"""
        t = t % DÖNGÜ
        asılı = lambda u: HAVA[1] + .012 * math.sin(u * 5)
        if t < BIRAK: return asılı(t), Rb, 1.
        if t < İLK_T + .012:                               # son karede yarısı suda
            q = min((t - BIRAK) / (İLK_T - BIRAK), 1)
            return asılı(BIRAK) * (1 - q * q) + .004 * q * q, Rb, 1 + .09 * q
        if t > 15.6:
            vardı = float(np.mean(s.Dts + s.Dsü < t))
            if vardı > 0:
                return asılı(t - DÖNGÜ), Rb * vardı ** (1 / 3), 1.
        return None

    def hdr(s, buf, t, C, proj):
        """Işıyan her şey: bulanıklık/ışıma öncesi, 1080 genişlikte doğrusal tampona."""
        P1 = lambda p: proj(np.asarray(p, float).reshape(1, 3), C)[0]
        f = 1.7 * 1080
        # toz
        T = s.Tp + .16 * np.sin(2 * math.pi * s.Tn * t / DÖNGÜ + s.Tφ)
        S = proj(T, C)
        g = 1 - .72 * (ara(t, 1.2, 2.2) - ara(t, 8.4, 9.4))
        for i in range(len(T)):
            x, y, z = S[i]
            if z < .5 or not (0 < x < 1080 and 0 < y < 1420): continue
            p = g * (.5 + .5 * math.sin(2 * math.pi * 3 * t / DÖNGÜ * s.Tn[i, 0] + s.Tφ[i, 1])) * min(1, (z - .5) / .8)
            if s.Tg[i] >= 0: harf_bas(buf, M2, s.Tg[i], x, y, 30 / z + 3, .3 * math.sin(s.Tφ[i, 2] + t * .7), .50, .34, .15, .75 * p, True)
            else: isik_bas(buf, x, y, 2.6 / z + .6, .62 * p, .46 * p, .24 * p)
        s.iğneler(buf, t, P1)
        s.damlalar(buf, t, P1, f)
        # suya dönen harfler
        τ = t - s.Std
        for i in np.where((τ > 0) & (τ < s.Sö))[0]:
            a = τ[i]; k = a / s.Sö[i]
            p = s.Sp[i] + s.Sv[i] * a * (1 - .25 * k) + .10 * k * np.sin(s.Sφ[i] + a * 3.1)
            p[1] += .10 * a - .62 * a * a
            if p[1] < 0: continue
            x, y, z = P1(p)
            if z < .4 or not (-20 < x < 1100 and -20 < y < 1500): continue
            v = min(a / .08, 1) * (1 - k) ** .8
            c = s.Sc[i] * 1.7 + np.array([.10, .06, .02]) + math.exp(-a / .16) * np.array([.9, .55, .25])
            if s.Sg[i] >= 0: harf_bas(buf, M2, s.Sg[i], x, y, 46 / z + 3, s.Sw[i] * a, *c, v, True)
            else: isik_bas(buf, x, y, 3.0 / z + .5, *(c * v * 1.3))
        # damlada toplanan harfler
        if t > 13.8:
            for i in np.where(t > s.Dtd)[0]:
                a = t - s.Dtd[i]; k = (t - s.Dts[i]) / s.Dsü[i]
                if k >= 1: continue
                k = float(yum(k)) if k > 0 else 0.
                yer = s.Dp[i] + np.array([0, .10, 0]) * min(a, .8) + .03 * np.sin(s.Dφ[i] + a * np.array([2.1, 1.7, 2.6]))
                q = s.Dφ[i] + s.Dw[i] * k
                R = .42 * k * (1 - k) * 2.2
                yer = yer * (1 - k) + HAVA * k + np.array([math.cos(q) * R, .3 * R * math.sin(q * 1.3), math.sin(q) * R])
                x, y, z = P1(yer)
                c = s.Dc[i] * (1 - k) * 1.8 + np.array([.95, .20, .16]) * (.25 + .9 * k) + math.exp(-a / .16) * np.array([.8, .5, .2])
                harf_bas(buf, M2, s.Dg[i], x, y, 48 / z * (1 - .45 * k) + 3, 3 * math.sin(s.Dφ[i] + a), *c, min(a / .08, 1), True)
        b = s.boncuk_durumu(t)
        if b:
            s.boncuk(buf, t, *b, P1, f)

    def boncuk(s, buf, t, y, r, uz, P1, f, yön=1.):
        """yön = -1: sudaki yansıması"""
        p = P1((0, y * yön, 0))
        R = f * r / p[2]
        isik_bas(buf, p[0], p[1], R * 2.4, .030, .004, .007)
        boncuk_bas(buf, p[0], p[1], R / uz ** .5, R * uz, .97, yön)
        if yön < 0: isik_bas(buf, p[0], p[1], R * .75, .55, .07, .05)
        a = 2 * math.pi * t / 6
        q = s.Bp @ np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        for i in np.argsort(q[:, 2]):
            d = .5 + .5 * q[i, 2]
            harf_bas(buf, M2, s.Bg[i], p[0] + q[i, 0] * R * .92, p[1] - yön * q[i, 1] * R * .92 * uz, R * (.24 + .20 * d), yön * .35 * math.sin(i * 1.3), 1.15, .62, .30, .10 + .90 * d ** 1.6, True)

    def damlalar(s, buf, t, P1, f):
        for t0, tür, sat, d in olaylar:
            if tür == "damla":
                c, öd, b = d
                τ = t - t0
                k = BOYA[b, 2] * .9 + BOYA[b, 1] * .8
                if -.30 < τ < 0 and t0 > İLK_T:
                    h = lambda u: 1.15 * (1 - min(max((u + .30) / .30, 0), 1) ** 2)
                    p, q = P1((c.real, h(τ), c.imag)), P1((c.real, h(τ - .03), c.imag))
                    r = f * .026 * (öd / .4) ** .5 / p[2]
                    çubuk_bas(buf, p[0], p[1], q[0], q[1], r, r * .5, *(k * 1.6), 1., 0.)
                    isik_bas(buf, p[0], p[1], r * .55, 1.3, 1.2, 1.1)
                if 0 <= τ < .55:
                    p = P1((c.real, 0, c.imag))
                    g = math.exp(-τ / .07) * (1.6 if t0 == İLK_T else .8)
                    isik_bas(buf, p[0], p[1], f * (.05 + .5 * τ) / p[2], *(k * g))
                    # taç sıçrama
                    for i in range(15 if t0 == İLK_T else 6):
                        a = i * 2.399 + t0 * 7; v = .55 + .35 * math.sin(i * 5.1)
                        R = .05 + v * τ * .55; y = (1.55 + .5 * math.cos(i * 3.7)) * τ * (1.0 if t0 == İLK_T else .6) - 4.6 * τ * τ
                        if y > 0:
                            q = P1((c.real + R * math.cos(a), y, c.imag + R * math.sin(a)))
                            isik_bas(buf, q[0], q[1], f * (.0032 + .0030 * abs(math.sin(i * 7.3))) / q[2], *(k * 2.4 * (1 - τ / .55)))
            elif tür == "serp":
                for t1, c, r, b in _serpinti(t0, *d):
                    τ = t - t1
                    if -.12 < τ < .16:
                        k = BOYA[b, 2] * .8 + BOYA[b, 1]
                        if τ < 0:
                            p, q = P1((c.real, -τ * 5, c.imag)), P1((c.real, -τ * 5 + .16, c.imag))
                            çubuk_bas(buf, p[0], p[1], q[0], q[1], f * .007 / p[2] + .5, 1., *(k * 1.3), 1., 0.)
                        else:
                            p = P1((c.real, 0, c.imag)); isik_bas(buf, p[0], p[1], f * .03 / p[2], *(k * .7 * math.exp(-τ / .05)))

    def iğneler(s, buf, t, P1):
        def iğne(x, z, g, boy=.5):
            if g <= .01: return
            a, b = P1((x, 0, z)), P1((x, boy, z))
            çubuk_bas(buf, a[0], a[1], b[0], b[1], 1.5, 3.4, 1.0, .80, .48, 1.15 * g, .02 * g)
            isik_bas(buf, a[0], a[1], 5.5, 1.5 * g, 1.1 * g, .6 * g)
            isik_bas(buf, a[0], a[1], 20, .10 * g, .06 * g, .025 * g)
        for t0, tür, sat, d in olaylar:
            τ = t - t0
            if tür == "gelgit" and 0 < τ < d[2] + .1:
                ara_, güç, süre = d
                uç = -1.9 + 3.9 * yumuşak(τ / süre)
                for k in range(-4, 5):
                    y = 1 - 2 * (k % 2)
                    z = y * (uç - .06)
                    iğne(k * ara_, z, 1 - float(yum(abs(z), 1.25, 1.65)))
            elif tür == "burgu" and 0 < τ < d[2] + .1:
                r, a, süre = d
                for c, y in yuvalar():
                    if abs(c.real) > 1.15 or abs(c.imag) > 1.55: continue
                    q = (τ - .3 * min(abs(c) / 1.6, 1)) / (süre - .18)
                    if 0 < q < 1:
                        m = yumuşak(q)
                        w = c + r * .62 * (1 - m) ** .8 * np.exp(1j * (y * a * m * .8 + c.real * 9))
                        iğne(w.real, w.imag, math.sin(math.pi * q) ** .6 * .85, .22)
            elif tür == "iğne" and 0 < τ < .30:
                yön, güç = d
                m = yumuşak(τ / .26)
                w = yön * (.10 + .78 * m if güç > 0 else .98 - .62 * m)
                iğne(w.real, w.imag, math.sin(math.pi * min(τ / .30, 1)) ** .5, .55)

    # ── panel katmanı: sRGB, ışımasız ────────────────────────────────────
    def koddan_suya(s, img, t, C, proj):
        """Yanan satırın harfleri yerinden kopar, damlada buluşur."""
        for t0, tür, sat, d in olaylar:
            if tür != "damla": continue
            c, öd, b = d
            ilk = t0 == İLK_T
            var = BIRAK - .02 if ilk else t0
            if t > 17: tt = t - DÖNGÜ
            else: tt = t
            if not var - .62 < tt < var: continue
            ren = hx(BOYA_RENK[BOYA_NO[b]]) * .8 + .2
            hed = proj(np.array([HAVA if ilk else (c.real, .02, c.imag)]), C)[0]
            L = s.sat_harf[t0]
            for i, (sü, g) in enumerate(L):
                gec = .16 * ((i * .618) % 1)
                k = (tt - (var - .56 + gec)) / .40
                if not 0 < k < 1: continue
                x0, y0 = harf_yeri(sat - 1, sü, max(tt, 0) if t <= 17 else 0)
                e = k * k * (3 - 2 * k); e = e * .75 + k * k * .25
                yan = math.sin(i * 2.4) * 120
                x = x0 * (1 - e) + hed[0] * e + yan * math.sin(math.pi * k) * (1 - k * .5)
                y = y0 * (1 - e) + hed[1] * e - 60 * math.sin(math.pi * k)
                a = min(k / .12, 1) * min((1 - k) / .10, 1)
                harf_bas(img, M2, g, x, y, 30 * (1 - .55 * e), math.sin(i * 1.7) * 2.2 * math.sin(math.pi * k), *ren, .95 * a, False)
                isik_bas(img, x, y, 15 * (1 - .4 * e), *(ren * .10 * a))

    def laleden_koda(s, img, t, C, proj, satır_ışığı):
        """Dağılan lalenin harfleri panele yağar, ilk satırları yeniden yazar."""
        if not 13.8 < t < OTUR: return
        from harf import M1
        S = proj(s.Pp, C)
        for i, (r, c, ch) in enumerate(s.hedef):
            if t < s.Ptd[i]: continue
            x1, y1 = SOL + c * EN + EN / 2, TEPE + r * ARA + ARA / 2
            a = t - s.Ptd[i]
            k = (t - s.Pts[i]) / (s.Ptl[i] - s.Pts[i])
            ışıma = math.exp(-max(t - s.Ptl[i], 0) / .22) if k >= 1 else 1.
            if k > .86:                                               # yerine oturan harf
                q = min((k - .86) / .14, 1)
                m = M1[s.Pg[i]]; yy, xx = int(TEPE + r * ARA), SOL + c * EN
                g = (satır_ışığı(np.arange(yy, min(yy + ARA, 1920)) + .5) * q)[:, None]
                ren = s.Prenk[i] * (1 - ışıma * .6) + np.array([1, .86, .6], np.float32) * ışıma * .6
                w = (m[:min(ARA, 1920 - yy)] * np.minimum(g * (1 + ışıma), np.maximum(g, 1)))[..., None].astype(np.float32)
                z = img[yy:yy + ARA, xx:xx + EN]; z += ren * w - z * np.minimum(w, 1)
            if k < 1:
                e = float(yum(max(k, 0)))
                sx, sy = S[i, 0] + 10 * math.sin(i + a * 2.2), S[i, 1] - 16 * min(a, 1.2)
                b0 = 44 / max(S[i, 2], .5)
                yay = math.sin(math.pi * max(min(e, 1), 0))
                x = sx * (1 - e) + x1 * e + s.Pyay[i, 0] * 70 * yay
                y = sy * (1 - e) + y1 * e - (36 + 30 * s.Pyay[i, 1]) * yay
                sol = np.clip(s.Pc[i] * 1.6 + .12, 0, 1) ** .45
                ren = sol * (1 - e) + (s.Prenk[i] * .5 + np.array([.5, .42, .28])) * e
                al = min(a / .10, 1) * (1 if k < .86 else 1 - (k - .86) / .14)
                harf_bas(img, M2, s.Pg[i], x, y, b0 * (1 - e) + 30 * e, s.Pdön[i] * (1 - e) ** 2 * min(a, 1), *[float(v) for v in ren], .95 * al, False)
                isik_bas(img, x, y, 11, *(ren * .07 * al))


def ara(t, a, b):
    return float(yum(t, a, b))


@njit(fastmath=True, cache=True)
def boncuk_bas(buf, x, y, rx, ry, g, yön):
    """Cam damla: koyu lâl gövde, ışıyan kenar, içinden geçen ışığın odağı"""
    for j in range(max(int(y - ry) - 2, 0), min(int(y + ry) + 3, buf.shape[0])):
        for i in range(max(int(x - rx) - 2, 0), min(int(x + rx) + 3, buf.shape[1])):
            u, v = (i + .5 - x) / rx, (j + .5 - y) / ry * yön
            q = u * u + v * v
            al = min(max((1 - math.sqrt(q)) * rx + .5, 0.), 1.)
            if al <= 0: continue
            nz = math.sqrt(max(1 - q, 0.))
            f = 1 - nz
            f5 = f * f * f * f * f
            # gövde: üstü koyu, altı içinden geçen ışıkla aydınlık
            t = min(max(.5 + .62 * (v * .86 + u * .34), 0.), 1.)
            t = t * t * (3 - 2 * t)
            r = .012 + .235 * t * t; e = .0012 + .010 * t * t; b = .0030 + .016 * t * t
            # alt kenarda toplanan ışık hilali
            d = math.sqrt((u - .10) ** 2 + (v - .16) ** 2)
            w = math.exp(-((d - .70) / .115) ** 2) * min(max((v * .86 + u * .40 - .22) / .55, 0.), 1.)
            r += w * 1.55; e += w * .30; b += w * .17
            w = math.exp(-((u - .22) ** 2 + (v - .50) ** 2) / .055)
            r += w * .85; e += w * .26; b += w * .10
            # kenar kırılması: karanlık halka, sonra ince ışık
            r *= 1 - .55 * math.exp(-((f - .52) / .13) ** 2); e *= 1 - .5 * math.exp(-((f - .52) / .13) ** 2)
            r += .95 * f5 + .050 * f; e += .20 * f5 + .010 * f; b += .27 * f5 + .022 * f
            # pencere parlaması
            pu, pv = u + .37 + .10 * v, v + .45 - .12 * u
            w = min(max((.150 - abs(pu)) / .030, 0.), 1.) * min(max((.120 - abs(pv)) / .030, 0.), 1.)
            w *= .55 + .45 * min(max((pv + .12) / .24, 0.), 1.)
            r += w * 1.9; e += w * 1.75; b += w * 1.8
            w = math.exp(-((u + .10) ** 2 / .09 + (v + .80) ** 2 / .0028))
            r += w * .30; e += w * .34; b += w * .50
            a = al * g
            buf[j, i, 0] = buf[j, i, 0] * (1 - a) + r * a
            buf[j, i, 1] = buf[j, i, 1] * (1 - a) + e * a
            buf[j, i, 2] = buf[j, i, 2] * (1 - a) + b * a
            if buf.shape[2] == 4:
                buf[j, i, 3] = buf[j, i, 3] * (1 - a) + a
