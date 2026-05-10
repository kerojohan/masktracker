from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker


ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = ROOT / "clip.mp4"
OUTPUT_DIR = ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track moving blobs in clip.mp4 using OpenCV + Roboflow trackers.")
    parser.add_argument("--min-area", type=float, default=90.0, help="Minimum contour area in pixels.")
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=0.05,
        help="Reject detections larger than this fraction of the frame area.",
    )
    parser.add_argument("--warmup-frames", type=int, default=30, help="Initial frames used to learn the background.")
    parser.add_argument("--display", action="store_true", help="Show a live preview window while processing.")
    return parser.parse_args()


def detections_from_mask(mask: np.ndarray, frame_shape: tuple[int, int, int], min_area: float, max_area_ratio: float) -> sv.Detections:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = frame_shape[0] * frame_shape[1]
    max_area = frame_area * max_area_ratio

    boxes: list[list[float]] = []
    confidences: list[float] = []
    class_ids: list[int] = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if w < 3 or h < 3:
            continue

        boxes.append([float(x), float(y), float(x + w), float(y + h)])
        confidences.append(min(0.99, 0.5 + (area / max(min_area, 1.0)) * 0.05))
        class_ids.append(0)

    if not boxes:
        return sv.Detections.empty()

    return sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float32),
        confidence=np.asarray(confidences, dtype=np.float32),
        class_id=np.asarray(class_ids, dtype=int),
    )


def prepare_mask(frame: np.ndarray, subtractor: cv2.BackgroundSubtractor, learning_rate: float) -> np.ndarray:
    fg_mask = subtractor.apply(frame, learningRate=learning_rate)
    _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)
    return fg_mask


def annotate_frame(frame: np.ndarray, tracked: sv.Detections) -> np.ndarray:
    annotated = frame.copy()
    tracker_ids = tracked.tracker_id if tracked.tracker_id is not None else np.full(len(tracked), -1, dtype=int)

    for xyxy, tracker_id in zip(tracked.xyxy.astype(int), tracker_ids):
        if tracker_id < 0:
            continue

        x1, y1, x2, y2 = xyxy.tolist()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            annotated,
            f"ID {int(tracker_id)}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def main() -> int:
    args = parse_args()
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    output_video = OUTPUT_DIR / "clip.motion.tracked.mp4"
    output_mot = OUTPUT_DIR / "clip.motion.mot.txt"

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=32, detectShadows=False)
    tracker = ByteTrackTracker(
        high_conf_det_threshold=0.1,
        minimum_iou_threshold=0.2,
        minimum_consecutive_frames=1,
        lost_track_buffer=15,
        track_activation_threshold=0.1,
    )

    mot_lines: list[str] = []
    frame_index = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            learning_rate = 0.05 if frame_index < args.warmup_frames else 0.001
            mask = prepare_mask(frame, subtractor, learning_rate)
            detections = detections_from_mask(mask, frame.shape, args.min_area, args.max_area_ratio)
            tracked = tracker.update(detections)

            tracker_ids = tracked.tracker_id if tracked.tracker_id is not None else np.full(len(tracked), -1, dtype=int)
            for xyxy, confidence, tracker_id in zip(
                tracked.xyxy,
                tracked.confidence if tracked.confidence is not None else np.ones(len(tracked), dtype=np.float32),
                tracker_ids,
            ):
                if tracker_id < 0:
                    continue

                x1, y1, x2, y2 = xyxy.tolist()
                width_box = x2 - x1
                height_box = y2 - y1
                mot_lines.append(
                    f"{frame_index + 1},{int(tracker_id)},{x1:.2f},{y1:.2f},{width_box:.2f},{height_box:.2f},{float(confidence):.4f},-1,-1,-1"
                )

            annotated = annotate_frame(frame, tracked)
            writer.write(annotated)

            if args.display:
                cv2.imshow("motion tracking", annotated)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            frame_index += 1
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    output_mot.write_text("\n".join(mot_lines) + ("\n" if mot_lines else ""), encoding="utf-8")
    print(f"Processed {frame_index} frames")
    print(f"Video: {output_video}")
    print(f"MOT: {output_mot}")
    print(f"Tracks written: {len(mot_lines)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
