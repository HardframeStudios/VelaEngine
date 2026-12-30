"""Dump every mesh of a .glb (world transforms ignored) as one raw file for rev_new.rs.
Usage: python3 -I glb_dump.py out_dir a.glb b.glb ..."""
import json, struct, sys, os
import numpy as np
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
def acc(g, b, i):
    a = g["accessors"][i]; v = g["bufferViews"][a["bufferView"]]
    d = np.dtype(CT[a["componentType"]]); n = NC[a["type"]]
    off = v.get("byteOffset", 0) + a.get("byteOffset", 0); st = v.get("byteStride", d.itemsize * n)
    raw = np.frombuffer(b, np.uint8, (a["count"] - 1) * st + d.itemsize * n, off)
    idx = np.arange(a["count"])[:, None] * st + np.arange(d.itemsize * n)
    r = raw[idx].tobytes(); r = np.frombuffer(r, d).reshape(a["count"], n)
    if a.get("normalized"): r = r.astype(np.float32) / np.iinfo(d).max
    return r
for path in sys.argv[2:]:
    data = open(path, "rb").read(); jl = struct.unpack("<I", data[12:16])[0]
    g = json.loads(data[20:20 + jl]); b = data[20 + jl + 8:]
    V, I, base = [], [], 0
    for m in g.get("meshes", []):
        for p in m["primitives"]:
            if p.get("mode", 4) != 4 or "POSITION" not in p["attributes"]: continue
            try:
                pos = acc(g, b, p["attributes"]["POSITION"]).astype(np.float32)
                nrm = acc(g, b, p["attributes"]["NORMAL"]).astype(np.float32) if "NORMAL" in p["attributes"] else np.tile(np.float32([0, 1, 0]), (len(pos), 1))
                uv = acc(g, b, p["attributes"]["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in p["attributes"] else np.zeros((len(pos), 2), np.float32)
                ix = acc(g, b, p["indices"]).astype(np.uint32).ravel() if "indices" in p else np.arange(len(pos), dtype=np.uint32)
            except (KeyError, ValueError, IndexError) as e:
                print("skip", path, repr(e)); continue
            V.append(np.hstack([pos, nrm, uv])); I.append(ix + base); base += len(pos)
    if not V: continue
    V = np.vstack(V).astype("<f4"); I = np.concatenate(I).astype("<u4")
    out = os.path.join(sys.argv[1], os.path.splitext(os.path.basename(path))[0] + ".raw")
    with open(out, "wb") as f: f.write(struct.pack("<II", len(V), len(I))); f.write(V.tobytes()); f.write(I.tobytes())
    print(os.path.basename(out), len(V), "verts", len(I) // 3, "tris")
