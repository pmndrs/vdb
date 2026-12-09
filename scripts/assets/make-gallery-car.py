"""Make the examples' `fixtures/gallery/car.glb` (demo 12's props) from Khronos's CarConcept.

Source: KhronosGroup/glTF-Sample-Assets `Models/CarConcept/glTF-Binary/CarConcept.glb` at 44b6f9b (11,778,688 bytes,
sha256 c272098089d78c5cd9fd9f24ff50ee8acf8d932c55f2d55fc10adb6c8998966b). CarConcept by Eric Chadwick, Darmstadt
Graphics Group GmbH, 2024, CC BY 4.0. Its Khronos and 3D Commerce logos are trademarks, not under the CC licence, so
this removes them. Changes (recorded in the file's asset.copyright and in examples/assets.manifest.json):

- image 3 (licence plate and badges: the Khronos logo) -> black; image 10 (tyre sidewall: both logos) -> its flat grey;
- the 2048^2 AO atlas -> 1024^2, the tyre normal map 1024^2 -> 512^2;
- TANGENT dropped (three derives the tangent frame), NORMAL -> normalized int8 (KHR_mesh_quantization, no decoder).

Usage: python3 -I scripts/assets/make-gallery-car.py <CarConcept.glb> fixtures/gallery/car.glb  (needs numpy, Pillow)
"""
import io, json, struct, sys
import numpy as np
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
b = open(src, "rb").read()
jl = struct.unpack("<I", b[12:16])[0]
j = json.loads(b[20:20 + jl])
bin0 = 20 + jl + 8
binchunk = b[bin0:bin0 + struct.unpack("<I", b[20 + jl:24 + jl])[0]]

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

def read_acc(a):
    acc = j["accessors"][a]
    bv = j["bufferViews"][acc["bufferView"]]
    dt = np.dtype(CT[acc["componentType"]])
    nc = NC[acc["type"]]
    esz = dt.itemsize * nc
    stride = bv.get("byteStride", esz)
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    cnt = acc["count"]
    raw = np.frombuffer(binchunk, np.uint8, count=stride * (cnt - 1) + esz, offset=off)
    rows = np.lib.stride_tricks.as_strided(raw, (cnt, esz), (stride, 1))
    return np.ascontiguousarray(rows).view(dt).reshape(cnt, nc)

def image_bytes(i):
    bv = j["bufferViews"][j["images"][i]["bufferView"]]
    o = bv.get("byteOffset", 0)
    return binchunk[o:o + bv["byteLength"]]

def png(img):
    out = io.BytesIO(); img.save(out, "PNG", optimize=True); return out.getvalue()

images = []
for i in range(len(j["images"])):
    im = Image.open(io.BytesIO(image_bytes(i)))
    if i == 3:
        im = Image.new("RGB", im.size, (0, 0, 0))
    elif i == 10:
        im = Image.new(im.mode, im.size, im.convert(im.mode).getpixel((4, 4)))
    elif i == 2:
        im = im.resize((1024, 1024), Image.LANCZOS)
    elif i == 11:
        im = im.resize((512, 512), Image.LANCZOS)
    images.append(png(im))

# New buffer: one view per accessor (and per image).
out = bytearray()
views = []
def add_view(data, stride=None, target=None):
    while len(out) % 4: out.append(0)
    v = {"buffer": 0, "byteOffset": len(out), "byteLength": len(data)}
    if stride: v["byteStride"] = stride
    if target: v["target"] = target
    out.extend(data); views.append(v); return len(views) - 1

used = {}
for m in j["meshes"]:
    for p in m["primitives"]:
        p["attributes"].pop("TANGENT", None)
        for k, a in p["attributes"].items(): used.setdefault(a, set()).add(k)
        if "indices" in p: used.setdefault(p["indices"], set()).add("INDICES")
        for t in p.get("targets", []):
            raise SystemExit("morph targets not handled")

newacc, remap = [], {}
for a in sorted(used):
    acc = dict(j["accessors"][a]); acc.pop("byteOffset", None)
    data = read_acc(a)
    if used[a] == {"NORMAL"}:
        n = data.astype(np.float64)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        q = np.zeros((len(n), 4), np.int8)
        q[:, :3] = np.clip(np.round(n * 127), -127, 127)
        acc.update(componentType=5120, normalized=True)
        acc.pop("min", None); acc.pop("max", None)
        acc["bufferView"] = add_view(q.tobytes(), stride=4, target=34962)
    elif "INDICES" in used[a]:
        acc["bufferView"] = add_view(data.tobytes(), target=34963)
    else:
        es = data.dtype.itemsize * data.shape[1]
        acc["bufferView"] = add_view(data.tobytes(), stride=es if es % 4 == 0 else None, target=34962)
    remap[a] = len(newacc); newacc.append(acc)

for m in j["meshes"]:
    for p in m["primitives"]:
        p["attributes"] = {k: remap[a] for k, a in p["attributes"].items()}
        if "indices" in p: p["indices"] = remap[p["indices"]]
for i, im in enumerate(images):
    j["images"][i]["bufferView"] = add_view(im)
    j["images"][i]["mimeType"] = "image/png"
for s in j.get("skins", []) + j.get("animations", []):
    raise SystemExit("skins/animations not handled")

j["accessors"] = newacc
j["bufferViews"] = views
while len(out) % 4: out.append(0)
j["buffers"] = [{"byteLength": len(out)}]
for key in ("extensionsUsed", "extensionsRequired"):
    j.setdefault(key, [])
    if "KHR_mesh_quantization" not in j[key]: j[key].append("KHR_mesh_quantization")
j["asset"]["copyright"] = (
    "CarConcept by Eric Chadwick, Darmstadt Graphics Group GmbH, 2024 (Khronos glTF-Sample-Assets), CC BY 4.0. "
    "Modified for @pmndrs/vdb: Khronos and 3D Commerce logos removed, textures resized, tangents dropped, normals quantized."
)
j["asset"]["generator"] = "@pmndrs/vdb scratch slim.py (from " + j["asset"].get("generator", "?") + ")"

js = json.dumps(j, separators=(",", ":")).encode()
while len(js) % 4: js += b" "
total = 12 + 8 + len(js) + 8 + len(out)
glb = struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(out), 0x004E4942) + bytes(out)
open(dst, "wb").write(glb)
print(dst, len(glb) / 1e6, "MB")
