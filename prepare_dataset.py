import argparse
import random
from pathlib import Path
import cv2
import torch
from facenet_pytorch import MTCNN
from PIL import Image

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def collect_videos(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def extract_faces(videos: list[Path], out_dir: Path, mtcnn: MTCNN, step: int, size: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    for vid_idx, video_path in enumerate(videos):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[SKIP] Не удалось открыть: {video_path}")
            continue

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                boxes, _ = mtcnn.detect(pil)

                if boxes is not None and len(boxes) > 0:
                    x1, y1, x2, y2 = [int(v) for v in boxes[0]]
                    w, h = pil.size
                    pad_x = int((x2 - x1) * 0.15)
                    pad_y = int((y2 - y1) * 0.15)

                    cx1 = max(0, x1 - pad_x)
                    cy1 = max(0, y1 - pad_y)
                    cx2 = min(w, x2 + pad_x)
                    cy2 = min(h, y2 + pad_y)

                    if cx2 > cx1 and cy2 > cy1:
                        face = pil.crop((cx1, cy1, cx2, cy2)).resize((size, size))
                        out_name = f"v{vid_idx:03d}_f{frame_idx:06d}.jpg"
                        face.save(out_dir / out_name, quality=92)
                        saved += 1

            frame_idx += 1

        cap.release()

    return saved


def main():
    parser = argparse.ArgumentParser(description="Нарезка лиц из видео в train/val без утечки кадров")
    parser.add_argument("--src_dir", type=Path, default=Path("raw_videos"))
    parser.add_argument("--out_dir", type=Path, default=Path("dataset"))
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--step", type=int, default=10, help="Брать каждый N-й кадр")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Совместимость с чекпоинтами facenet-pytorch в PyTorch 2.6+
    orig_load = torch.load
    torch.load = lambda *a, **kw: orig_load(*a, **{"weights_only": False, **kw})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mtcnn = MTCNN(keep_all=False, device=device, min_face_size=40)

    rng = random.Random(args.seed)

    for label in ("real", "fake"):
        videos = collect_videos(args.src_dir / label)
        if not videos:
            print(f"[WARN] Нет видео в {args.src_dir / label}")
            continue

        rng.shuffle(videos)
        val_count = max(1, int(len(videos) * args.val_ratio)) if len(videos) > 1 else 0
        val_videos = videos[:val_count]
        train_videos = videos[val_count:]

        n_train = extract_faces(train_videos, args.out_dir / "train" / label, mtcnn, args.step, args.size)
        n_val = extract_faces(val_videos, args.out_dir / "val" / label, mtcnn, args.step, args.size)
        print(f"[{label}] videos: train={len(train_videos)}, val={len(val_videos)} | faces: train={n_train}, val={n_val}")


if __name__ == "__main__":
    main()