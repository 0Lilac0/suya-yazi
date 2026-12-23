"""cicek - lalenin geometrisi. Yaprak suda düz bir ebru parçasıyken (k=0)
boyu değişmeden bükülür ve kadehe kapanır (k=1)."""
import math
import numpy as np

PI = math.pi
BOY = .86                      # hatip çiçeğinin yarıçapı = yaprak boyu


def yum(x, a=0., b=1.):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def en(σ):
    """Badem biçimli, hançer uçlu İstanbul lalesi yaprağı: yarım genişlik / boy"""
    return .262 * np.sin(PI * np.clip(σ, 0, 1) ** .74) ** 1.12


def eğim(σ, k, açık):
    """Yaprak boyunca teğet açısı. k: 0 düz → 1 kapalı kadeh"""
    θ = PI / 2 * yum(σ, 0, .50) + math.radians(9) * np.sin(PI * yum(σ, .35, .95)) - math.radians(38) * yum(σ, .74, 1.02)
    return θ * k * (1 - .17 * açık * yum(σ, .05, .6))


def _üçgen(ng, ns, nu, baş):
    """ng ızgara için üçgen indisleri"""
    i, j = np.meshgrid(np.arange(ns - 1), np.arange(nu - 1), indexing="ij")
    a = (i * nu + j).ravel()
    q = np.stack([np.stack([a, a + 1, a + nu], 1), np.stack([a + 1, a + nu + 1, a + nu], 1)], 1).reshape(-1, 3)
    off = np.arange(ng)[:, None, None] * ns * nu
    return (q[None] + off + baş).reshape(-1, 3)


def _normal(P):
    du = np.gradient(P, axis=-2)
    ds = np.gradient(P, axis=-3)
    n = np.cross(du, ds)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


def laleler(c, boy, k, sap, dön, açık, çöz, alfa, par, doku_c, t, ns=26, nu=11, yaprak=True, büyü=None, taban=None, ölç=1.):
    """Hepsi (nt,) dizileri; c ve doku_c (nt,2). Köşe değerleri ve üçgenler döner."""
    nt = len(boy)
    büyü = np.ones(nt) if büyü is None else büyü
    taban = np.zeros((nt, 3)) if taban is None else taban
    σ = np.linspace(0, 1, ns)
    u = np.linspace(-1, 1, nu)
    j = np.arange(6)
    A, T, n0 = [], [], 0

    # ── taç yapraklar ──
    iç = (j % 2)[None, :, None]                                   # 3 iç, 3 dış yaprak
    kk = np.clip(k[:, None, None] * (1.16 - .16 * iç) - .05 * (1 - iç) * np.sin(PI * k[:, None, None]), 0, 1.04)
    aç = açık[:, None, None] * (1.12 - .55 * iç)
    sal = .035 * np.sin(t * 2 * PI / 3.6 + c[:, 0] * 3 + c[:, 1] * 2)[:, None, None] * k[:, None, None]
    φ = dön[:, None] + PI / 6 + j[None] * PI / 3
    θ = eğim(σ[None, None], kk, aç + sal * 1.4 * np.cos(φ)[..., None])
    L = BOY * boy * büyü
    ds = L[:, None, None] / (ns - 1)
    co, si = np.cos(θ), np.sin(θ)
    r = np.concatenate([np.zeros((nt, 6, 1)), np.cumsum((co[..., 1:] + co[..., :-1]) / 2, -1)], -1) * ds
    h = np.concatenate([np.zeros((nt, 6, 1)), np.cumsum((si[..., 1:] + si[..., :-1]) / 2, -1)], -1) * ds
    r = r * (1 - .10 * iç * k[:, None, None])
    w = en(σ)[None, None] * L[:, None, None]
    l = w[..., None] * u
    κ = kk / np.maximum(r * 1.02, .055 * L[:, None, None])
    κ = κ[..., None] + 1e-4
    lat = np.sin(l * κ) / κ
    inw = (1 - np.cos(l * κ)) / κ
    kıv = (.020 * np.sin(σ[None, None, :, None] * 9 + j[None, :, None, None] * 2.1) * np.abs(u) ** 3 * k[:, None, None, None]) * L[:, None, None, None]
    inw = inw + kıv
    pr = r[..., None] - si[..., None] * inw
    ph = h[..., None] + co[..., None] * inw + sap[:, None, None, None]
    cr, sr = np.cos(φ)[..., None, None], np.sin(φ)[..., None, None]
    eğik = .05 * np.sin(t * 2 * PI / 6 + c[:, 0] * 2 - c[:, 1])[:, None, None, None] * sap[:, None, None, None]
    X = c[:, 0, None, None, None] + pr * cr - lat * sr + eğik * .6
    Z = c[:, 1, None, None, None] + pr * sr + lat * cr
    P = np.stack([X, ph, Z], -1)
    N = _normal(P)
    s = σ[None, None, :, None] * BOY
    lf = en(σ)[None, None, :, None] * BOY * u
    fx = doku_c[:, 0, None, None, None] + (s * cr - lf * sr) * (np.minimum(boy, 1) * ölç)[:, None, None, None]
    fz = doku_c[:, 1, None, None, None] + (s * sr + lf * cr) * (np.minimum(boy, 1) * ölç)[:, None, None, None]
    kenar = (1 - np.abs(u)) * w[..., None]
    B = np.broadcast_to
    sh = X.shape
    g = lambda q: B(q[:, None, None, None], sh)
    kalp = np.stack([c[:, 0] + eğik[:, 0, 0, 0] * .6, sap + .30 * L * np.maximum(k, .12), c[:, 1]], -1)
    A.append(np.stack([fx, fz, B(kenar, sh), B(σ[None, None, :, None], sh), N[..., 0], N[..., 1], N[..., 2], X, ph, Z,
                       g(kalp[:, 0]), g(kalp[:, 1]), g(kalp[:, 2]), g(boy), g(çöz), g(alfa), np.zeros(sh), g(par), g(taban[:, 0]), g(taban[:, 1]), g(taban[:, 2])], -1).reshape(-1, 21))
    T.append(_üçgen(nt * 6, ns, nu, n0))
    n0 += nt * 6 * ns * nu
    if not yaprak:
        return np.concatenate(A), np.concatenate(T)

    # ── sap ──
    m, q = 9, 7
    y = np.linspace(0, 1, m)
    a = np.linspace(0, 2 * PI, q)
    rr = (.0165 * boy)[:, None, None] * (1 - .25 * y)[None, :, None]
    eğ = eğik[:, 0, 0, 0][:, None, None] * .6 * (y ** 1.6)[None, :, None]
    X = c[:, 0, None, None] + rr * np.cos(a) + eğ
    Z = c[:, 1, None, None] + rr * np.sin(a)
    Yy = B(sap[:, None, None] * y[None, :, None], X.shape)
    P = np.stack([X, Yy, Z], -1)[:, None]
    N = np.stack([B(np.cos(a), X.shape), np.zeros(X.shape), B(np.sin(a), X.shape)], -1)[:, None]
    sh = P.shape[:-1]
    g = lambda q: B(q[:, None, None, None], sh)
    A.append(np.stack([B(doku_c[:, 0, None, None, None] + .3 * y[None, None, :, None], sh), g(doku_c[:, 1]),
                       np.full(sh, .05), B(y[None, None, :, None], sh), N[..., 0], N[..., 1], N[..., 2], P[..., 0], P[..., 1], P[..., 2],
                       g(kalp[:, 0]), g(kalp[:, 1]), g(kalp[:, 2]), g(boy), g(çöz), g(alfa * (sap > .02)), np.ones(sh), g(par * .8), g(taban[:, 0]), g(taban[:, 1]), g(taban[:, 2])], -1).reshape(-1, 21))
    T.append(_üçgen(nt, m, q, n0))
    n0 += nt * m * q

    # ── yapraklar ──
    ny, mu = max(ns // 2 + 2, 8), (9 if ns > 40 else 5)
    σ2, u2 = np.linspace(0, 1, ny), np.linspace(-1, 1, mu)
    q = c[:, 0] * 5 + c[:, 1] * 3
    φ = np.array([-.10, PI + .22, PI / 2 + .3])[None] + .45 * np.stack([np.sin(q), np.sin(q * 1.7 + 1), np.sin(q * 2.3 + 2)], 1)
    gb = np.clip(sap / (.62 * boy), 0, 1)[:, None, None]
    Ly = (np.array([.92, .78, .70])[None] * boy[:, None])[..., None] * gb
    θ = np.radians(90) - np.radians(np.array([58, 70, 40]))[None, :, None] * np.clip(σ2, 0, 1)[None, None] ** 1.9 + sal
    ds = Ly / (ny - 1)
    co, si = np.cos(θ), np.sin(θ)
    r = np.concatenate([np.zeros((nt, 3, 1)), np.cumsum((co[..., 1:] + co[..., :-1]) / 2, -1)], -1) * ds + .012 * boy[:, None, None]
    h = np.concatenate([np.zeros((nt, 3, 1)), np.cumsum((si[..., 1:] + si[..., :-1]) / 2, -1)], -1) * ds
    w = .050 * boy[:, None, None] * gb * np.sin(PI * np.clip(σ2 * .95 + .05, 0, 1) ** .78)[None, None] ** 1.15
    l = w[..., None] * u2
    inw = np.abs(u2) * w[..., None] * .75
    cr, sr = np.cos(φ)[..., None, None], np.sin(φ)[..., None, None]
    pr = r[..., None] - si[..., None] * inw
    ph = h[..., None] + co[..., None] * inw
    X = c[:, 0, None, None, None] + pr * cr - l * sr
    Z = c[:, 1, None, None, None] + pr * sr + l * cr
    P = np.stack([X, ph, Z], -1)
    N = _normal(P)
    sh = X.shape
    g = lambda q: B(q[:, None, None, None], sh)
    A.append(np.stack([B(doku_c[:, 0, None, None, None] + .8 * σ2[None, None, :, None], sh), B(doku_c[:, 1, None, None, None] + l, sh),
                       B((1 - np.abs(u2)) * w[..., None], sh), B(σ2[None, None, :, None], sh), N[..., 0], N[..., 1], N[..., 2], X, B(ph, sh), Z,
                       g(kalp[:, 0]), g(kalp[:, 1]), g(kalp[:, 2]), g(boy), g(çöz), g(alfa * (sap > .02)), np.ones(sh), g(par * .8), g(taban[:, 0]), g(taban[:, 1]), g(taban[:, 2])], -1).reshape(-1, 21))
    T.append(_üçgen(nt * 3, ny, mu, n0))
    return np.concatenate(A), np.concatenate(T)
