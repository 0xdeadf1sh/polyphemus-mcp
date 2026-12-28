"""Compares the photo preparation in src/ with the libraries the contracts name.

parity.py <photo dir> <polyembed> <client_models dir> [scrfd.onnx]
Needs numpy, opencv-python, Pillow and, with an SCRFD model, onnxruntime.
"""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

CRATE = Path(__file__).resolve().parent.parent


def grey(m):
    return cv2.cvtColor(m, cv2.COLOR_RGB2GRAY)


def blob(g, floor, share):
    f = 256 / max(g.shape)
    small = cv2.resize(g, (round(g.shape[1] * f), round(g.shape[0] * f)), interpolation=cv2.INTER_AREA)
    mask = (small > max(floor, share * np.percentile(small, 99))).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return None if n < 2 else stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])]


def fundus(m):
    b = blob(grey(m), 10, 0.08)
    if b is None:
        return m
    s = max(m.shape[:2]) / 256
    x0, y0 = int(b[0] * s), int(b[1] * s)
    c = m[y0 : int(np.ceil((b[1] + b[3]) * s)), x0 : int(np.ceil((b[0] + b[2]) * s))]
    side = max(c.shape[:2])
    out = np.zeros((side, side, 3), np.uint8)
    oy, ox = (side - c.shape[0]) // 2, (side - c.shape[1]) // 2
    out[oy : oy + c.shape[0], ox : ox + c.shape[1]] = c
    return out


def dermoscopic(m):
    g = grey(m)
    h, w = g.shape
    k = max(2, int(0.03 * min(h, w)))
    rim = np.concatenate([g[:k].ravel(), g[-k:].ravel(), g[:, :k].ravel(), g[:, -k:].ravel()])
    if (rim < 25).mean() < 0.6:
        return m
    b = blob(g, 25, 0.15)
    if b is None:
        return m
    s = 256 / max(h, w)
    x0, y0 = int(b[0] / s), int(b[1] / s)
    x1, y1 = min(w, int(np.ceil((b[0] + b[2]) / s))), min(h, int(np.ceil((b[1] + b[3]) / s)))
    ok = (x1 - x0) * (y1 - y0) >= 0.2 * w * h and 0.9 <= (x1 - x0) / (y1 - y0) <= 1.1
    return m[y0:y1, x0:x1] if ok and 0.7 <= b[4] / (b[2] * b[3]) <= 0.9 else m


def jpeg(m):
    _, b = cv2.imencode(".jpg", m[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    return cv2.imdecode(b, cv2.IMREAD_COLOR)[:, :, ::-1]


def special(m, tag, res):
    m = {"fundus-all": fundus, "skin-dermoscopic": dermoscopic}.get(tag, lambda v: v)(m)
    ref = max(m.shape[:2]) if tag == "fundus-all" else min(m.shape[:2])
    if ref > 512:
        f = 512 / ref
        m = cv2.resize(m, (round(m.shape[1] * f), round(m.shape[0] * f)), interpolation=cv2.INTER_AREA)
    return np.asarray(Image.fromarray(jpeg(m)).resize((res, res), Image.BICUBIC))


def face(m, p):
    e0, e1, m0, m1 = np.asarray(p, float).reshape(4, 2)
    eye, mouth = (e0 + e1) / 2, (m0 + m1) / 2
    e2e, e2m = e1 - e0, mouth - eye
    x = e2e - np.flipud(e2m) * [-1, 1]
    x = x / np.hypot(*x) * max(2 * np.hypot(*e2e), 1.8 * np.hypot(*e2m))
    y = np.flipud(x) * [-1, 1]
    c = eye + 0.1 * e2m
    side = 2 * np.hypot(*x)
    s = min(512, max(16, round(side)))
    quad = np.float32([c - x - y, c - x + y, c + x + y, c + x - y])
    t = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [0, s], [s, s], [s, 0]]))
    m = cv2.warpPerspective(m, t, (s, s), flags=cv2.INTER_LINEAR if side > s else cv2.INTER_CUBIC)
    return cv2.resize(jpeg(m), (224, 224), interpolation=cv2.INTER_AREA if s > 224 else cv2.INTER_CUBIC)


def scrfd(path, m):
    import onnxruntime

    net = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    f = 640 / max(m.shape[:2])
    small = cv2.resize(m, (int(m.shape[1] * f), int(m.shape[0] * f)))
    x = np.zeros((640, 640, 3), np.float32)
    x[: small.shape[0], : small.shape[1]] = small
    out = net.run(None, {net.get_inputs()[0].name: ((x - 127.5) / 128).transpose(2, 0, 1)[None]})
    best = (0.5, None)
    for i, stride in enumerate((8, 16, 32)):
        score, kps = out[i].ravel(), out[6 + i].reshape(-1, 5, 2) * stride
        k = int(score.argmax())
        if score[k] > best[0]:
            cell = np.array([k // 2 % (640 // stride), k // 2 // (640 // stride)]) * stride
            best = (score[k], (cell + kps[k]) / f)
    p = best[1]
    if p is None:
        return None
    pair = lambda a, b: [a, b] if a[0] <= b[0] else [b, a]
    return np.array(pair(p[0], p[1]) + pair(p[3], p[4]))


def embed(tool, pte, m):
    x = (m.astype(np.float32) / 255 - 0.5) / 0.5
    raw = x.transpose(2, 0, 1).astype("<f4").tobytes()
    out = subprocess.run([tool, pte, str(m.shape[0]), "1"], input=raw, capture_output=True, check=True)
    return np.frombuffer(out.stdout, "<f4")


def main():
    photos, tool, models = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3])
    env = {**os.environ, "PHOTOS": str(photos)}
    cmd = ["cargo", "test", "-q", "write_prepared_photos", "--", "--ignored", "--nocapture"]
    subprocess.run(cmd, cwd=CRATE, env=env, check=True)

    def compare(name, tag, model, a, b):
        pte = str(models / model / "embedder_qat_int8.pte")
        d = np.abs(a.astype(int) - b.astype(int))
        cos = float(embed(tool, pte, a) @ embed(tool, pte, b))
        print(f"{name:28} {tag:18} mean {d.mean():.3f} max {d.max():3d} cosine {cos:.5f}")

    for f in sorted(p for p in photos.iterdir() if p.is_file()):
        m = np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB"))
        read = lambda tag, res: np.fromfile(photos / "out" / f"{f.name}.{tag}.rgb", np.uint8).reshape(res, res, 3)
        for tag, res in (("fundus-all", 448), ("eye-external", 384), ("skin-dermoscopic", 384), ("skin-clinical", 384)):
            compare(f.name, tag, tag.split("-")[0], read(tag, res), special(m, tag, res))
        pts = photos / "out" / f"{f.name}.points"
        if not pts.exists():
            continue
        p = [float(v) for v in pts.read_text().split()]
        compare(f.name, "face", "face", read("face", 224), face(m, p))
        q = scrfd(sys.argv[4], m) if len(sys.argv) > 4 else None
        if q is not None:
            off = np.hypot(*(np.reshape(p, (4, 2)) - q).T) / np.hypot(*(q[1] - q[0]))
            print(f"{f.name:28} landmarks off SCRFD by {off.round(3)} of the eye distance")
            compare(f.name, "face vs SCRFD", "face", read("face", 224), face(m, q))


main()
