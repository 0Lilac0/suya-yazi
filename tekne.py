"""tekne - ebru teknesi: saat, boyalar ve sahneye giden olaylar.

ebru.py'deki her çağrı, çalıştığı satırı ve zamanını buraya kaydeder.
Görüntü (goruntu.py) ve müzik (ses.py) aynı kayıttan üretilir; bu yüzden
panelde yanan satır, sahnede o an olan şeydir.
"""
import sys
from numba import njit
from numpy import sqrt, exp, pi

NOTA = .2            # bir sekizlik (sn)
DÖNGÜ = 18.0         # 10 ölçü 9/8 aksak
İLK = .8             # ilk damlanın suya değdiği an
AKSAK = (2, 2, 2, 3)

lâl, çivit, firuze, zırnık, üstübeç, gece, su = range(7)

olaylar = []         # (t, tür, satır, değerler)
_saat = [İLK]
_vuruş = [0]


@njit
def abs2(d):
    return d.real * d.real + d.imag * d.imag


def _kaydet(tür, t, *değer):
    olaylar.append((t, tür, sys._getframe(2).f_lineno, değer))


def damlat(x, z, öd, boya, nota=None):
    """Tekneye bir damla boya. Süresi verilmezse sıradaki aksak vuruşu alır."""
    _kaydet("damla", _saat[0], complex(x, z), öd, boya)
    if nota is None:
        nota = AKSAK[_vuruş[0] % 4]
        _vuruş[0] += 1
    _saat[0] += nota * NOTA


def serp(n, öd):
    """Fırçadan serpilen küçük damlalar: son uzun vuruşun içine sığar."""
    _kaydet("serp", _saat[0] - 2 * NOTA, n, öd)


def gelgit(ara, güç, nota=4.5):
    _kaydet("gelgit", _saat[0], ara, güç, nota * NOTA)
    _saat[0] += nota * NOTA


def burk(r, a, nota=4.5):
    _kaydet("burgu", _saat[0], r, a, nota * NOTA)
    _saat[0] += nota * NOTA


def iğnele(açı, güç, nota=.375):
    _kaydet("iğne", _saat[0], exp(1j * açı * pi / 180), güç)
    _saat[0] += nota * NOTA


def lale(x, z, boy, nota=9):
    _kaydet("lale", _saat[0], x, z, boy)
    _saat[0] += nota * NOTA


def bahçe(boy, nota=9):
    _kaydet("bahçe", _saat[0], boy)
    _saat[0] += nota * NOTA


def mahya(yazı, nota=12):
    _kaydet("mahya", _saat[0], yazı)
    _saat[0] += nota * NOTA


def dağıt(nota=6):
    _kaydet("dağıt", _saat[0])
    _saat[0] += nota * NOTA


def yağdır(nota=9):
    _kaydet("yağdır", _saat[0])
    _saat[0] += nota * NOTA


@njit
def kabar(x):
    """İğnenin etkisi: merkezde sıfır, taç yaprağın ortasında en güçlü."""
    if x <= 0 or x >= 1:
        return 0.
    a = min(x / .22, 1.)
    b = min((1 - x) / .45, 1.)
    return a * a * (3 - 2 * a) * b * b * (3 - 2 * b)
