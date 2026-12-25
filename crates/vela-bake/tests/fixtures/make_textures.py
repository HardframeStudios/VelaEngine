"""Make the .ktx2 fixtures of tests/suite/textures.rs, whose `texel` functions repeat the formulas.

    python3 make_textures.py OUTPUT_DIR        needs toktx (KTX-Software) and basisu
"""
import math, pathlib, struct, subprocess, sys, tempfile, zlib

SIDE = 32
out = pathlib.Path(sys.argv[1])


def png(path, w, h, texel):
    rows = b"".join(b"\0" + b"".join(bytes(texel(x, y)) for x in range(w)) for y in range(h))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    head = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return path


def hdr(path, w, h, texel):
    def rgbe(c):
        mantissa, exponent = math.frexp(max(c))
        scale = mantissa * 256 / max(c)
        return bytes([*(int(v * scale) for v in c), exponent + 128])
    body = b"".join(rgbe(texel(x, y)) for y in range(h) for x in range(w))
    path.write_bytes(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode() + body)
    return path


def color(layer):
    def texel(x, y):
        if layer == 0:
            return x * 8, y * 8, 128, 255 - x * 4
        return 200, x * 8, y * 4, 255 if (x // 8 + y // 8) % 2 else 0
    return texel


def orm(x, y):
    return 255 - x * 4, 64 + y * 4, 255 if x >= 16 else 0, 255


def normal(x, y):
    nx, ny = (x - 16) * 5, (y - 16) * 5
    return 128 + nx, 128 + ny, 128 + math.isqrt(127 * 127 - nx * nx - ny * ny), 255


def light(x, y):
    r = (1 + x % 4 / 4) * 2 ** (x // 4 - 4) * (1 + y // 16)
    return r, r / 2, r / 4


def run(*args):
    subprocess.run([str(a) for a in args], check=True, stdout=subprocess.DEVNULL)


def toktx(name, *args):
    run("toktx", "--t2", *args[:-1], out / name, *args[-1])


etc1s = ["--encode", "etc1s", "--clevel", "4", "--qlevel", "255", "--genmipmap"]
uastc = ["--encode", "uastc", "--uastc_quality", "2", "--zcmp", "19", "--genmipmap"]
srgb, linear = ["--assign_oetf", "srgb"], ["--assign_oetf", "linear", "--assign_primaries", "none"]
with tempfile.TemporaryDirectory() as folder:
    folder = pathlib.Path(folder)
    layers = [png(folder / f"color{i}.png", SIDE, SIDE, color(i)) for i in range(2)]
    toktx("color-etc1s.ktx2", *etc1s, *srgb, "--layers", "2", layers)
    toktx("color-uastc.ktx2", *uastc, *srgb, layers[:1])
    toktx("orm-etc1s.ktx2", *etc1s, *linear, [png(folder / "orm.png", SIDE, SIDE, orm)])
    normals = [png(folder / "normal.png", SIDE, SIDE, normal)]
    toktx("normal-uastc.ktx2", *uastc, *linear, normals)
    toktx("normal-xy-etc1s.ktx2", *etc1s, *linear, "--normal_mode", normals)
    toktx("color-rgba8.ktx2", "--zcmp", "19", "--genmipmap", *srgb, [png(folder / "odd.png", 18, 13, color(0))])
    source = hdr(folder / "light.hdr", SIDE, SIDE, light)
    for mode in ("6x6i", "4x4"):
        run("basisu", f"-hdr_{mode}", "-mipmap", "-file", source, "-output_file", out / f"light-{mode}.ktx2")
    (out / "light.hdr").write_bytes(source.read_bytes())
