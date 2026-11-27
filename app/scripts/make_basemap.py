"""Descarga una sola vez los mosaicos de OpenStreetMap que cubren la ruta y los une en UNA imagen (public/img/mapa_base.jpg).
Asi la app no depende de servidores de mosaicos al cargar. Uso: python scripts/make_basemap.py   (requiere Pillow)."""
import io, json, math, os, time, urllib.request
from PIL import Image
Z = 15; PAD = 0.012
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
r = json.load(open(f"{ROOT}/public/data/route.json")); la = [p[0] for p in r["polyline"]]; lo = [p[1] for p in r["polyline"]]
s, n, w, e = min(la) - PAD, max(la) + PAD, min(lo) - PAD, max(lo) + PAD
def tx(lon): return int((lon + 180) / 360 * 2 ** Z)
def ty(lat): return int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * 2 ** Z)
x0, x1, y0, y1 = tx(w), tx(e), ty(n), ty(s)
def lon_of(x): return x / 2 ** Z * 360 - 180
def lat_of(y): return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2 ** Z))))
img = Image.new("RGB", ((x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256))
for x in range(x0, x1 + 1):
    for y in range(y0, y1 + 1):
        req = urllib.request.Request(f"https://tile.openstreetmap.org/{Z}/{x}/{y}.png", headers={"User-Agent": "proyecto-academico-puntualidad-buses/1.0 (descarga unica)"})
        img.paste(Image.open(io.BytesIO(urllib.request.urlopen(req, timeout=30).read())).convert("RGB"), ((x - x0) * 256, (y - y0) * 256)); time.sleep(0.15)
os.makedirs(f"{ROOT}/public/img", exist_ok=True); img.save(f"{ROOT}/public/img/mapa_base.jpg", quality=82, optimize=True)
json.dump({"south": lat_of(y1 + 1), "north": lat_of(y0), "west": lon_of(x0), "east": lon_of(x1 + 1), "width": img.width, "height": img.height}, open(f"{ROOT}/public/img/mapa_base.json", "w"))
print(img.size, round(os.path.getsize(f"{ROOT}/public/img/mapa_base.jpg") / 1e3), "KB")
