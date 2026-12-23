"""sahne - kamera, su, gökyüzü ve üçgen çizici (numba)."""
import math
import numpy as np
from numba import njit
from desen import toplu_geri, renk

F = 1.70                       # odak (genişlik birimi)
SİS_R = (.0105, .0178, .0350)   # ufukta su, şehir ve sisin buluştuğu renk
MERKEZ = (.5, .365)            # asal nokta: (x/G, y/Y) kare içinde


@njit(fastmath=True, inline="always")
def kos(x):
    """Dalgalar için hızlı kosinüs (hata < 1e-7): yalnız dört işlem, döngüde vektörleşir."""
    x = x * .15915494309189535
    x = abs(x - math.floor(x + .5))                # 0 - yarım tur
    y = .25 - x                                    # cos(2πx) = sin(2πy)
    z = y * y
    return y * (6.283185307179586 + z * (-41.341702240399755 + z * (81.60524927607504 + z * (-76.70585975306136
           + z * (42.05869394489765 + z * (-15.094642576822984 + z * 3.8199525848482803))))))


# ── gökyüzü ──────────────────────────────────────────────────────────────
@njit(fastmath=True, cache=True)
def gök(dx, dy, dz, SIL, KANDİL, gece, AZ, EL, ufuk):
    """Bakış yönündeki gökyüzü rengi. SIL: silüet RGBA, KANDİL: mahya ışıkları."""
    if gece <= 0 and ufuk <= 0:
        return .0009, .0014, .0042
    h = math.sqrt(dx * dx + dz * dz) + 1e-9
    e = dy / h
    az = math.atan2(dx, dz)
    s = math.exp(-max(e, 0.) / .150)
    s2 = math.exp(-max(e, 0.) / .042)
    r = .0009 + gece * (.0014 + .0052 * s + .0100 * s2)
    g = .0014 + gece * (.0027 + .0130 * s + .0170 * s2)
    b = .0042 + gece * (.0105 + .0350 * s + .0300 * s2)
    c = ufuk * (.75 * math.exp(-max(e, 0.) / .10) + .25 * math.exp(-max(e, 0.) / .35)) * math.exp(-(az / .42) ** 2)
    r += .0045 * c; g += .0120 * c; b += .0230 * c
    c = math.exp(-(az / .17) ** 2) * gece          # şehrin ardındaki sıcak ışık
    r += (.0300 * s2 + .0060 * s) * c
    g += (.0190 * s2 + .0050 * s) * c
    b += (.0100 * s2 + .0060 * s) * c
    if e > .06 and gece > .02:                     # yıldızlar
        ux, uy = az / .017, e / .017
        i0, j0 = math.floor(ux), math.floor(uy)
        h1 = math.sin(i0 * 127.1 + j0 * 311.7) * 43758.5453; h1 -= math.floor(h1)
        if h1 > .62:
            h2 = math.sin(i0 * 269.5 + j0 * 183.3) * 43758.5453; h2 -= math.floor(h2)
            h3 = math.sin(i0 * 419.2 + j0 * 371.9) * 43758.5453; h3 -= math.floor(h3)
            q0, q1 = ux - i0 - .2 - .6 * h2, uy - j0 - .2 - .6 * h3
            w = math.exp(-(q0 * q0 + q1 * q1) / .0019) * (h1 - .62) ** 2 * 6.5 * gece * min((e - .06) / .1, 1.)
            r += w * (.8 + .2 * h2); g += w * .9; b += w * (1.1 - .1 * h2)
    q0, q1 = az + .178, e - .216                   # ince hilal
    d1 = math.sqrt(q0 * q0 + q1 * q1)
    if d1 < .12 and gece > .02:
        d2 = math.sqrt((q0 - .0058) ** 2 + (q1 - .0030) ** 2)
        w = min(max((.0135 - d1) / .0007 + .5, 0.), 1.) * min(max((d2 - .0121) / .0007 + .5, 0.), 1.)
        w = w * .85 + .011 * math.exp(-d1 / .020)
        r += w * gece * 1.0; g += w * gece * .93; b += w * gece * .80
    if e >= 0 and gece > .001:
        n, m = SIL.shape[0], SIL.shape[1]
        x = (az / AZ * .5 + .5) * m - .5
        y = min((1 - e / EL) * n - .5, n - 1.001)          # ufka kadar dolu
        if 0 <= x < m - 1 and 0 <= y < n - 1:
            i, j = int(x), int(y)
            fx, fy = x - i, y - j
            w00, w01, w10, w11 = (1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy
            q = [0., 0., 0., 0., 0., 0., 0.]
            for k in range(4):
                q[k] = SIL[j, i, k] * w00 + SIL[j, i + 1, k] * w01 + SIL[j + 1, i, k] * w10 + SIL[j + 1, i + 1, k] * w11
            for k in range(3):
                q[4 + k] = KANDİL[j, i, k] * w00 + KANDİL[j, i + 1, k] * w01 + KANDİL[j + 1, i, k] * w10 + KANDİL[j + 1, i + 1, k] * w11
            a = q[3] * min(gece * 3., 1.)
            r = r * (1 - a) + q[0] * gece + .0009 * a * (1 - gece) + q[4]
            g = g * (1 - a) + q[1] * gece + .0014 * a * (1 - gece) + q[5]
            b = b * (1 - a) + q[2] * gece + .0042 * a * (1 - gece) + q[6]
    if 0 <= e < .04 and gece > .001:               # tam ufukta gök, suyun sisiyle aynı renge iner
        a = math.exp(-(e / .0125) ** 2)
        c = ufuk * math.exp(-(az / .42) ** 2)
        r += (.0009 + gece * SİS_R[0] + .0045 * c - r) * a
        g += (.0014 + gece * SİS_R[1] + .0120 * c - g) * a
        b += (.0042 + gece * SİS_R[2] + .0230 * c - b) * a
    return r, g, b


# ── su yüzeyi ────────────────────────────────────────────────────────────
@njit(fastmath=True, cache=True)
def su_önü(K, i, j, f, G, cxp, cyp, C, film, HL, nh, YAN, yansı, SIL, KANDİL, gece, AZ, EL, sil0, silv, sils, SW, nsw, sis, ufuk):
    """Ekrandaki (i, j) noktasından geçen ışın: su ve gök. C: kamera [pos, sağ, üst, ileri]
       K = [renk(3), filmde kalan yansıma(3), filmin payı, okunacağı yer(2), ayrıntı, parlaklık, sis payı, sis(3)]"""
    cx, cy, cz = C[0, 0], C[0, 1], C[0, 2]
    px = (i + .5 - cxp) / f
    py = -(j + .5 - cyp) / f
    dx = C[3, 0] + px * C[1, 0] + py * C[2, 0]
    dy = C[3, 1] + px * C[1, 1] + py * C[2, 1]
    dz = C[3, 2] + px * C[1, 2] + py * C[2, 2]
    if dy >= -1e-4:
        K[0], K[1], K[2] = gök(dx, dy, dz, SIL, KANDİL, gece, AZ, EL, ufuk)
        K[6] = K[11] = 0.
        return
    L = math.sqrt(dx * dx + dy * dy + dz * dz)
    t = -cy / dy
    x, z = cx + t * dx, cz + t * dz
    D = t * L
    # dalgacıklar
    sx = sz = 0.
    for k in range(nsw):
        a = SW[k, 0] * x + SW[k, 1] * z + SW[k, 2]
        q = D / SW[k, 4]
        q *= q
        w = SW[k, 3] * kos(a) / (1 + q * q)     # kısa dalgalar uzakta söner
        sx += SW[k, 0] * w; sz += SW[k, 1] * w
    uz = 1 / (1 + (D / 9.) ** 2)
    sx *= uz; sz *= uz
    for k in range(nh):
        ex, ez = x - HL[k, 0], z - HL[k, 1]
        q = math.sqrt(ex * ex + ez * ez) + 1e-6
        w = q - HL[k, 2]
        a = w / HL[k, 4]
        if a * a < 9:
            s = HL[k, 3] * math.exp(-a * a) * math.cos(w * HL[k, 5])
            sx += s * ex / q; sz += s * ez / q
    nl = 1 / math.sqrt(1 + sx * sx + sz * sz)
    nx, ny, nz = -sx * nl, nl, -sz * nl
    ux, uy, uz_ = dx / L, dy / L, dz / L
    ci = -(ux * nx + uy * ny + uz_ * nz)
    ci = max(ci, .02)
    fr = .035 + .85 * (1 - ci) ** 5
    rx, ry, rz = ux + 2 * ci * nx, abs(uy + 2 * ci * ny), uz_ + 2 * ci * nz
    # yansıyan gök
    gr, gg, gb = gök(rx, ry, rz, SIL, KANDİL, gece, AZ, EL, ufuk)
    # yumuşak ay ışığı kutusu (tepeden bakarken ıslaklık hissi)
    sb = rx * -.34 + ry * .86 + rz * .38
    if sb > .8:
        w = (sb - .8) / .2
        w = w * w * w * .62
        gr += w * .74; gg += w * .86; gb += w * 1.05
    # yansıyan laleler
    ya, yr, yg, yb = 0., 0., 0., 0.
    kx = i + (nx * C[1, 0] + nz * C[1, 2]) * f * .42 / (.4 + .25 * D)
    ky = j - (nx * C[3, 0] + nz * C[3, 2]) * f * .80 / (.4 + .25 * D)
    if yansı and 0 <= kx < G - 1 and 0 <= ky < YAN.shape[0] - 1:
        a, c = int(kx), int(ky)
        fx, fy = kx - a, ky - c
        w0, w1, w2, w3 = (1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy
        yr = YAN[c, a, 0] * w0 + YAN[c, a + 1, 0] * w1 + YAN[c + 1, a, 0] * w2 + YAN[c + 1, a + 1, 0] * w3
        yg = YAN[c, a, 1] * w0 + YAN[c, a + 1, 1] * w1 + YAN[c + 1, a, 1] * w2 + YAN[c + 1, a + 1, 1] * w3
        yb = YAN[c, a, 2] * w0 + YAN[c, a + 1, 2] * w1 + YAN[c + 1, a, 2] * w2 + YAN[c + 1, a + 1, 2] * w3
        ya = YAN[c, a, 3] * w0 + YAN[c, a + 1, 3] * w1 + YAN[c + 1, a, 3] * w2 + YAN[c + 1, a + 1, 3] * w3
    gr = gr * (1 - ya); gg = gg * (1 - ya); gb = gb * (1 - ya)
    r = .0010 + gr * fr + yr * (.07 + .95 * fr)
    g = .0019 + gg * fr + yg * (.07 + .95 * fr)
    b = .0052 + gb * fr + yb * (.07 + .95 * fr)
    K[0] = r; K[1] = g; K[2] = b
    K[3] = gr * fr; K[4] = gg * fr; K[5] = gb * fr
    # ebru filmi: hangi noktaya, ne kadar
    K[6] = 0.
    R = math.sqrt(x * x + z * z)
    if film and R < 3.4:
        va = 1.
        if silv > 0:
            q = (sil0 - R * silv) / sils
            q = 0. if q < 0 else (1. if q > 1 else q)
            va = 1 - q * q * (3 - 2 * q)
        if va > .004:
            K[6] = va
            K[7] = x + nx * .05; K[8] = z + nz * .05
            K[9] = 1 / (1 + (D * D / (f * -dy / L * D) * 95) ** 2)
            K[10] = 1. + .9 * (sx * -.34 + sz * .38) * 1.6
    # ufka doğru sis
    K[11] = 1 - math.exp(-(D / sis) ** 2)
    c = ufuk * math.exp(-(math.atan2(dx, dz) / .42) ** 2) if ufuk > 0 else 0.
    K[12] = .0009 + gece * SİS_R[0] + .0045 * c; K[13] = .0014 + gece * SİS_R[1] + .0120 * c; K[14] = .0042 + gece * SİS_R[2] + .0230 * c


@njit(fastmath=True, cache=True)
def su_örnekle(RGB, PI, PJ, N, K, V, S, f, G, cxp, cyp, C, op, n, HL, nh, YAN, yansı, SIL, KANDİL, gece, AZ, EL,
               BOYA, ALTIN, DOKU, ort, taze, sil0, silv, sils, SW, nsw, sis, ufuk):
    """(PI, PJ) noktalarındaki N ışının rengi. Film, işlemler geri yürünerek toplu okunur."""
    for a in range(0, N, 1024):
        m = min(1024, N - a)
        var = 0
        for s in range(m):
            su_önü(K[s], PI[a + s], PJ[a + s], f, G, cxp, cyp, C, n > 0, HL, nh, YAN, yansı, SIL, KANDİL, gece, AZ, EL, sil0, silv, sils, SW, nsw, sis, ufuk)
            if K[s, 6] > 0:
                V[0, var] = K[s, 7]; V[1, var] = K[s, 8]; S[2, var] = s
                var += 1
        if var:
            toplu_geri(V[0], V[1], V[2], S[0], var, op, n, S[1], V[3], V[4], V[5], V[6], S[3])
        for v in range(var):
            ink, s = S[1, v], S[2, v]
            if ink >= 0:
                k = K[s]
                er, eg, eb, al, tx = renk(ink, V[3, v], V[4, v], complex(V[5, v], V[6, v]), S[3, v], BOYA, ALTIN, DOKU, ort, k[9], taze)
                va = k[6] * (.55 if ink == 6 else 1.)
                k[0] = k[0] * (1 - va) + va * (er * k[10] + k[3])
                k[1] = k[1] * (1 - va) + va * (eg * k[10] + k[4])
                k[2] = k[2] * (1 - va) + va * (eb * k[10] + k[5])
        for s in range(m):
            q = K[s, 11]
            for c in range(3):
                RGB[a + s, c] = K[s, c] * (1 - q) + (q * K[s, 12 + c] if q > 0 else 0.)


@njit(fastmath=True, cache=True)
def su_çiz(out, G, Y, C, op, n, HL, nh, YAN, yansı, SIL, KANDİL, gece, AZ, EL,
           BOYA, ALTIN, DOKU, ort, taze, sil0, silv, sils, SW, nsw, cxp, cyp, sis, ufuk, ss, ek, eşik):
    """Her piksele ss×ss örnek (döndürülmüş ızgara); örnekler birbirinden ya da komşu
       pikselden eşik kadar ayrılıyorsa ek kadar örnek daha: ince çizgiler noktalanmasın."""
    f = F * G
    g, t = G // ss, ss * ss
    M = g * max(t, ek)
    PI, PJ, RGB = np.zeros(M), np.zeros(M), np.zeros((M, 3))
    K, V, S = np.zeros((1024, 15)), np.zeros((7, 1024)), np.zeros((4, 1024), np.int64)
    ORT, KÖK, üst, seç = np.zeros((g, 3)), np.zeros((g, 3)), np.zeros((g, 3)), np.zeros(g, np.int64)
    for J in range(Y // ss):
        for I in range(g):
            for q in range(t):
                i, j = I * ss + q % ss, J * ss + q // ss
                PI[I * t + q] = i + .5 - (j % ss + .5) / ss
                PJ[I * t + q] = j - .5 + (i % ss + .5) / ss
        su_örnekle(RGB, PI, PJ, g * t, K, V, S, f, G, cxp, cyp, C, op, n, HL, nh, YAN, yansı, SIL, KANDİL, gece, AZ, EL,
                   BOYA, ALTIN, DOKU, ort, taze, sil0, silv, sils, SW, nsw, sis, ufuk)
        ns = 0
        for I in range(g):
            fark = 0.
            for c in range(3):
                lo, hi, m = 9., 0., 0.
                for q in range(t):
                    v = RGB[I * t + q, c]
                    out[J * ss + q // ss, I * ss + q % ss, c] = v
                    m += v
                    v = math.sqrt(min(max(v, 0.), 1.5))
                    lo = min(lo, v); hi = max(hi, v)
                ORT[I, c] = m / t
                KÖK[I, c] = math.sqrt(min(max(m / t, 0.), 1.5))
                fark = max(fark, hi - lo)
                if I > 0: fark = max(fark, abs(KÖK[I, c] - KÖK[I - 1, c]))
                if J > 0: fark = max(fark, abs(KÖK[I, c] - üst[I, c]))
            if fark > eşik and ek > 0:
                for q in range(ek):                     # R2 dizisi: piksele eşit yayılan noktalar
                    PI[ns * ek + q] = (I + (.5 + (q + 1) * .7548776662) % 1.) * ss - .5
                    PJ[ns * ek + q] = (J + (.5 + (q + 1) * .5698402910) % 1.) * ss - .5
                seç[ns] = I
                ns += 1
        üst[:] = KÖK
        if ns == 0:
            continue
        su_örnekle(RGB, PI, PJ, ns * ek, K, V, S, f, G, cxp, cyp, C, op, n, HL, nh, YAN, yansı, SIL, KANDİL, gece, AZ, EL,
                   BOYA, ALTIN, DOKU, ort, taze, sil0, silv, sils, SW, nsw, sis, ufuk)
        for u in range(ns):
            I = seç[u]
            for c in range(3):
                e = 0.
                for q in range(ek): e += RGB[u * ek + q, c]
                d = (ORT[I, c] * t + e) / (t + ek) - ORT[I, c]
                for q in range(t):
                    out[J * ss + q // ss, I * ss + q % ss, c] += d


# ── yaprak çizici ────────────────────────────────────────────────────────
@njit(fastmath=True, cache=True)
def doku_oku(T, x0, dx, fx, fz):
    N = T.shape[0]
    u = (fx - x0) / dx - .5
    v = (fz - x0) / dx - .5
    u = min(max(u, 0.), N - 1.001); v = min(max(v, 0.), N - 1.001)
    i, j = int(u), int(v)
    a, b = u - i, v - j
    w0, w1, w2, w3 = (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b
    return (T[j, i, 0] * w0 + T[j, i + 1, 0] * w1 + T[j + 1, i, 0] * w2 + T[j + 1, i + 1, 0] * w3,
            T[j, i, 1] * w0 + T[j, i + 1, 1] * w1 + T[j + 1, i, 1] * w2 + T[j + 1, i + 1, 1] * w3,
            T[j, i, 2] * w0 + T[j, i + 1, 2] * w1 + T[j + 1, i, 2] * w2 + T[j + 1, i + 1, 2] * w3,
            T[j, i, 3] * w0 + T[j, i + 1, 3] * w1 + T[j + 1, i, 3] * w2 + T[j + 1, i + 1, 3] * w3,
            T[j, i, 4] * w0 + T[j, i + 1, 4] * w1 + T[j + 1, i, 4] * w2 + T[j + 1, i + 1, 4] * w3)


@njit(fastmath=True, cache=True)
def gürültü(x, y):
    """ucuz, sürekli gürültü (0-1)"""
    return .5 + .25 * (math.sin(x * 12.7 + 3.1 * math.sin(y * 7.3)) + math.sin(y * 15.1 + 2.7 * math.sin(x * 9.1 + 1.3)))


@njit(fastmath=True, cache=True)
def üçgenler(buf, S, A, T, sıra, nt, tex, x0, dx, cam, SIS, sisR, px, ISIK, kesim, ss):
    """S: köşe ekran (x, y, uzaklık); A: köşe değerleri
       A = [fx, fz, kenar, σ, n(3), p(3), kalp(3), ölçek, çözülme, açıklık, tür, parıltı, taban(3)]"""
    G, Y = buf.shape[1], buf.shape[0]
    na = A.shape[1]
    v = np.zeros(na)
    for ti in range(nt):
        t = sıra[ti]
        a, b, c = T[t, 0], T[t, 1], T[t, 2]
        if S[a, 2] < .12 or S[b, 2] < .12 or S[c, 2] < .12:
            continue
        ax, ay, bx, by, cx, cy = S[a, 0], S[a, 1], S[b, 0], S[b, 1], S[c, 0], S[c, 1]
        ar = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(ar) < 1e-9:
            continue
        xa = max(int(math.floor(min(ax, bx, cx))), 0); xb = min(int(math.ceil(max(ax, bx, cx))), G - 1)
        ya = max(int(math.floor(min(ay, by, cy))), 0); yb = min(int(math.ceil(max(ay, by, cy))), Y - 1)
        if xa > xb or ya > yb:
            continue
        ia = 1 / ar
        # doku ve kenar değerleri bir örnekten ötekine ne kadar değişiyor
        x0a, x1a = (by - cy) * ia, (cy - ay) * ia
        y0a, y1a = (cx - bx) * ia, (ax - cx) * ia
        ux = (A[a, 0] - A[c, 0]) * x0a + (A[b, 0] - A[c, 0]) * x1a; vx = (A[a, 1] - A[c, 1]) * x0a + (A[b, 1] - A[c, 1]) * x1a
        uy = (A[a, 0] - A[c, 0]) * y0a + (A[b, 0] - A[c, 0]) * y1a; vy = (A[a, 1] - A[c, 1]) * y0a + (A[b, 1] - A[c, 1]) * y1a
        n1 = min(max(int(math.ceil(math.sqrt(ux * ux + vx * vx) / dx * .85)), 1), 8)
        n2 = min(max(int(math.ceil(math.sqrt(uy * uy + vy * vy) / dx * .85)), 1), 8)
        while n1 * n2 > 16:
            if n1 > n2: n1 -= 1
            else: n2 -= 1
        gk = math.sqrt(((A[a, 2] - A[c, 2]) * x0a + (A[b, 2] - A[c, 2]) * x1a) ** 2 + ((A[a, 2] - A[c, 2]) * y0a + (A[b, 2] - A[c, 2]) * y1a) ** 2)
        for y in range(ya, yb + 1):
            for x in range(xa, xb + 1):
                qx = x + 1. - (y % ss + .5) / ss
                qy = y + (x % ss + .5) / ss
                w0 = ((bx - qx) * (cy - qy) - (cx - qx) * (by - qy)) * ia
                w1 = ((cx - qx) * (ay - qy) - (ax - qx) * (cy - qy)) * ia
                w2 = 1 - w0 - w1
                # üst-sol kuralı yerine: ortak kenarda çift çizimi önleyen yarı-açık test
                if w0 < 0 or w1 < 0 or w2 <= 0:
                    continue
                for k in range(na):
                    v[k] = A[a, k] * w0 + A[b, k] * w1 + A[c, k] * w2
                D = S[a, 2] * w0 + S[b, 2] * w1 + S[c, 2] * w2
                r = g = bl = al = 0.
                for t1 in range(n1):                # yandan görünen yaprakta desen noktalanmasın
                    for t2 in range(n2):
                        q, q2 = (t1 + .5) / n1 - .5, (t2 + .5) / n2 - .5
                        h0, h1, h2, h3, h4 = doku_oku(tex, x0, dx, v[0] + ux * q + uy * q2, v[1] + vx * q + vy * q2)
                        r += h0; g += h1; bl += h2; al += h3
                q = 1 / (n1 * n2)
                r *= q; g *= q; bl *= q; al *= q
                nx, ny, nz = v[4], v[5], v[6]
                nl = 1 / (math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9)
                nx *= nl; ny *= nl; nz *= nl
                X, Yv, Z = v[7], v[8], v[9]
                ex, ey, ez = cam[0] - X, cam[1] - Yv, cam[2] - Z
                el = 1 / math.sqrt(ex * ex + ey * ey + ez * ez)
                ndv = (nx * ex + ny * ey + nz * ez) * el
                ön = 1. if ndv > 0 else -1.
                fres = (1 - abs(ndv))
                fres = fres * fres * fres
                sc = v[13]
                σ = v[3]
                tür = v[16]
                # kalpteki ışık
                lx, ly, lz = v[10] - X, v[11] - Yv, v[12] - Z
                l2 = lx * lx + ly * ly + lz * lz
                ndl = (nx * lx + ny * ly + nz * lz) / (math.sqrt(l2) + 1e-6) * ön
                par = v[17]
                gl = par / (1 + l2 / (.018 * sc * sc))
                dif = max(ndl, 0.) * 1.0 + max(-ndl, 0.) * .62 + .18
                gl *= dif
                # ay ışığı: arkadan-üstten, zarı geçer
                ay_ = (nx * ISIK[0] + ny * ISIK[1] + nz * ISIK[2]) * ön
                ay_ = .5 + .5 * abs(ay_) if ay_ < 0 else .55 + .75 * ay_
                kenar = v[2]
                pw = D * px
                pk = max(pw, gk)
                if tür < .5:
                    q = 1 - min(al, 1.)                 # mürekkepsiz yerler lalenin kendi rengi
                    q2 = .55 + .45 * (1 - σ)
                    r += v[18] * q * q2; g += v[19] * q * q2; bl += v[20] * q * q2
                    lum = .50 * ay_ + .35
                    r1 = r * (lum + 5.2 * gl) + .100 * gl
                    g1 = g * (lum + 3.6 * gl) + .036 * gl
                    b1 = bl * (lum + 2.4 * gl) + .010 * gl
                    # kenarda ince ışık + Fresnel
                    e = math.exp(-(kenar / (.0075 * sc + pk)) ** 2) * (.0075 * sc + pw) / (.0075 * sc + pk)
                    q = .30 + gl * 1.1 + kesim
                    r1 += e * .95 * q + fres * (r * 2.0 + .055)
                    g1 += e * .60 * q + fres * (g * 2.0 + .050)
                    b1 += e * .26 * q + fres * (bl * 2.0 + .070)
                    ka = .80 + .18 * fres + .12 * e
                    ka = min(ka, .985)
                else:                                   # sap ve yapraklar: firuze cam
                    lum = .60 * ay_ + .22
                    e = math.exp(-(kenar / (.0045 * sc + pk)) ** 2) * (.0045 * sc + pw) / (.0045 * sc + pk)
                    damar = .70 + .30 * math.cos(kenar / (.0052 * sc)) * min(1., .004 / pk)
                    q = .25 + .75 * σ
                    r1 = (.002 + .010 * q) * lum * damar + .16 * gl + (.10 * fres + .34 * e) * lum
                    g1 = (.020 + .110 * q) * lum * damar + .13 * gl + (.30 * fres + .30 * e) * lum
                    b1 = (.030 + .095 * q) * lum * damar + .07 * gl + (.33 * fres + .16 * e) * lum
                    ka = .93
                # açık kenar yumuşatması
                q = kenar / pk + .5
                if q < 1:
                    ka *= max(q, 0.)
                ka *= v[15]
                # çözülme: önce kıvılcım, sonra yokluk
                çöz = v[14]
                if çöz > 0:
                    nn = gürültü(v[0] * 3.1 + σ, v[1] * 3.1) * .55 + .45 * (1 - σ)
                    q = (nn - (çöz * 1.35 - .2)) / .10
                    if q <= 0:
                        continue
                    if q < 1:
                        r1 += (1 - q) * 1.5 * ka; g1 += (1 - q) * .95 * ka; b1 += (1 - q) * .55 * ka
                        ka *= q
                if ka <= .002:
                    continue
                # sis
                q = math.exp(-(D / sisR) ** 2)
                q = .08 + .92 * q
                r1 = r1 * q + SIS[0] * (1 - q); g1 = g1 * q + SIS[1] * (1 - q); b1 = b1 * q + SIS[2] * (1 - q)
                buf[y, x, 0] = buf[y, x, 0] * (1 - ka) + r1 * ka
                buf[y, x, 1] = buf[y, x, 1] * (1 - ka) + g1 * ka
                buf[y, x, 2] = buf[y, x, 2] * (1 - ka) + b1 * ka
                buf[y, x, 3] = buf[y, x, 3] * (1 - ka) + ka
