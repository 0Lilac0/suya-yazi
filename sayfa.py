"""sayfa - ebru.py'yi dokunulabilir bir sayfaya çevirir (index.html): satıra dokununca video o âna gider."""
import html
import json
import harf
from tekne import olaylar

BAŞ = {}
for t, tür, s, d in olaylar:
    BAŞ.setdefault(s, t)


def satır(n):
    s, r = harf.satırlar[n - 1], harf.RENKLER[n - 1]
    out, i = [], 0
    while i < len(s):
        j = i
        while j < len(s) and (s[j] == " " or r[j] == r[i] or s[i] == " "):
            if s[i] == " " and s[j] != " ": break
            j += 1
        p = html.escape(s[i:j])
        out.append(p if not s[i:j].strip() or r[i] == harf.RENK["yazı"] else f'<i style="color:{r[i]}">{p}</i>')
        i = j
    return "".join(out) or " "


def liste():
    L = []
    for n in range(1, len(harf.satırlar) + 1):
        if n in BAŞ:
            t = BAŞ[n]
            L.append(f'<li><button data-t="{t:.2f}"><time>{int(t)},{int(t * 10 + 1e-6) % 10}</time><code>{satır(n)}</code></button></li>')
        else:
            L.append(f"<li><code>{satır(n)}</code></li>")
    return "\n".join(L)


geçiş = [[round(float(a), 3), round(float(b), 3), int(c)] for a, b, c in zip(harf._t, harf._g, harf._s)]
boya = [[round(t, 3), harf.BOYA_RENK[harf.BOYA_NO[d[2]]]] for t, tür, s, d in olaylar if tür == "damla"]
s = open("sayfa/kalip.html", encoding="utf8").read()
s = s.replace("<!--SATIRLAR-->", liste()).replace("/*GEÇİŞ*/[]", json.dumps(geçiş)).replace("/*BOYA*/[]", json.dumps(boya))
open("index.html", "w", encoding="utf8").write(s)
print(len(s), "bayt,", len(BAŞ), "dokunulabilir satır")
