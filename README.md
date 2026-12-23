# Suya Yazı

<p align="center">
  <img src="onizleme.webp" width="324" alt="Harflerden bir damla suya düşer; ebruya, laleye ve İstanbul gecesine dönüşür">
</p>

18 saniyelik, kesintisiz dönen bir kod animasyonu. Koddan kopan harfler bir mürekkep damlasında toplanır. Damla suya düşünce, içi kodun kendi yazısıyla dolu bir ebru açılır. Desen taranır, burulur, laleye dönüşüp sudan kalkar; İstanbul silüetinin üstünde, mahyada "merhaba dünya" yanar. Sonunda laleler harflere dağılıp koda geri yağar.

**[Sesli izle](https://0lilac0.github.io/suya-yazi/)** · [Videoyu indir](suya-yazi.mp4?raw=true) (1080×1920, 60 fps, 29 MB)

## Ekrandaki kod gerçek

Videonun altında kayan yazı, [`ebru.py`](ebru.py) dosyasının kendisi. Dosyadaki her çağrı, çalıştığı satırı ve zamanını `tekne.py`'ye kaydeder. Görüntü de müzik de bu kayıttan üretilir. Bu yüzden parlayan satır, o an suda olan şeydir.

Desen hazır bir resim değil. Her piksel için işlemler sondan başa geri yürütülür ve o noktaya hangi boyanın düştüğü bulunur. `damla`, `tarak`, `burgu` ve `iğne` işlevleri, ekranda göründükleri hâliyle derlenip kullanılır.

| Dosya | İşi |
|---|---|
| `ebru.py` | Partisyon: videoda görünen kod |
| `tekne.py` | Saat, boyalar ve olay kaydı |
| `desen.py` | Ebru deseni |
| `sahne.py` | Kamera, su, gökyüzü, üçgen çizici |
| `cicek.py`, `silet.py` | Lale; İstanbul silüeti ve mahya |
| `harf.py`, `ucus.py` | Kod paneli; uçan harfler |
| `goruntu.py` | Bir anın karesini kurar |
| `ses.py` | Müzik: 9/8 aksak, tamamı sentez |
| `yap.py` | Kareleri paralel çizer, videoyu yazar |
| `sayfa.py` | `index.html`: satırına dokununca videoyu o âna götüren sayfa |

## Kendin çiz

Python 3.11 ya da üstü ve [ffmpeg](https://ffmpeg.org) gerekir.

```sh
pip install -r requirements.txt
python3 ses.py            # ses.wav
python3 yap.py --onizle   # onizleme.mp4: 360×640, 12 fps, yaklaşık iki dakika
python3 yap.py            # suya-yazi.mp4: 4 çekirdekte yaklaşık 45 dakika
python3 sayfa.py          # index.html
```

`yap.py` bütün çekirdekleri kullanır, her biri yaklaşık 0,8 GB bellek ister; azaltmak için `--isci 2` yaz. Yarıda kesilirse kaldığı yerden sürer.

## Yazı tipi

[JetBrains Mono](https://github.com/JetBrains/JetBrainsMono), SIL Open Font License 1.1 ([`font/OFL.txt`](font/OFL.txt)).
