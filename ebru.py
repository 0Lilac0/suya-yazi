# suya yazı
# yanan satır, o an suda olandır
from tekne import *

# damla kendine yer açar, gerisini iter
def damla(p, c, r):
    d = p - c
    return c + d * sqrt(1 - r*r / abs2(d))

# battal
damlat( .00,  .02, öd=.46, boya=lâl)
damlat( .38, -.44, öd=.42, boya=çivit)
damlat(-.44,  .36, öd=.40, boya=firuze)
damlat( .30,  .52, öd=.40, boya=zırnık)
serp(18, öd=.05)
damlat(-.40, -.52, öd=.42, boya=lâl)
damlat( .06, -.02, öd=.40, boya=çivit)
damlat(-.10,  .98, öd=.42, boya=gece)
damlat( .02,  .00, öd=.36, boya=üstübeç)
serp(26, öd=.05)

# gelgit: bir diş gider, bir diş gelir
def tarak(p, ara, güç, uç):
    k = round(p.real / ara)
    y = 1 - 2 * (k % 2)
    g = güç / (1 + exp((y * p.imag - uç) / .07))
    s = 1 - 2 * abs(p.real / ara - k)
    return p - 1j * y * g * s**3

gelgit(ara=.31, güç=.40)

# bülbül yuvası
def burgu(p, c, r, a):
    d = p - c
    q = min(abs(d) / r, 1)
    return c + d * exp(1j * a * (1 - q)**2)

burk(r=.27, a=7.5)

# hatip: iç içe damla, sonra iğne
for r, b in ((.74, su), (.40, lâl), (.29, zırnık),
             (.31, lâl), (.18, üstübeç)):
    damlat(0, 0, öd=r, boya=b, nota=.9)

def iğne(p, yön, güç):
    q = p * yön.conjugate()
    g = güç * exp(-abs(q.imag) / .07)
    return p - yön * g * kabar(q.real)

for k in range(12):
    iğnele(açı=90 + 150*k, güç=.3 - .5*(k % 2))

# lale: desen sudan kalkar
lale(0, 0, boy=1)
bahçe(boy=.7)

mahya("merhaba dünya")

# suya yazılan suya gider
dağıt()
yağdır()
