"""Teacher-free inference demo: run the student on images or a video and draw detections.

    python scripts/demo.py --checkpoint runs/E5/best.pt --inputs img1.jpg img2.jpg --out demo_out/
    python scripts/demo.py --checkpoint runs/E5/best.pt --inputs clip.mp4 --out demo_out/   # needs opencv-python
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from wkd_data.preprocess import boxes_from_letterbox, letterbox
from wkd_distill.model import load_student

COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212)]


@torch.no_grad()
def detect(model, meta, img: np.ndarray, conf: float):
    lb, info = letterbox(img, meta["input_size"], meta["preprocessing"].get("pad_value", 114))
    x = torch.from_numpy(np.ascontiguousarray(lb.astype(np.float32).transpose(2, 0, 1)) / 255.0)[None]
    d = model.predict(x, conf, meta["decode"]["max_det"])[0]  # end-to-end head, no NMS
    return boxes_from_letterbox(d["boxes"].numpy(), info), d["scores"].numpy(), d["labels"].numpy()


def draw(img: np.ndarray, boxes, scores, labels, classes) -> Image.Image:
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for b, s, c in zip(boxes, scores, labels):
        col = COLORS[int(c) % len(COLORS)]
        dr.rectangle(b.tolist(), outline=col, width=2)
        dr.text((b[0] + 2, b[1] + 2), f"{classes[int(c)]} {s:.2f}", fill=col)
    return im


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--conf", type=float, default=0.3)
    a = ap.parse_args()
    model, meta = load_student(a.checkpoint)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in map(Path, a.inputs):
        if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
            import cv2

            cap = cv2.VideoCapture(str(p))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            writer = None
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = frame[:, :, ::-1].copy()
                vis = np.asarray(draw(rgb, *detect(model, meta, rgb, a.conf), meta["classes"]))[:, :, ::-1]
                if writer is None:
                    writer = cv2.VideoWriter(str(out / f"{p.stem}_det.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(np.ascontiguousarray(vis))
            cap.release()
            if writer:
                writer.release()
        else:
            img = np.asarray(Image.open(p).convert("RGB"))
            draw(img, *detect(model, meta, img, a.conf), meta["classes"]).save(out / f"{p.stem}_det.jpg")
        print(f"done {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
