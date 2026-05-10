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
    parser.add_argument("--input", type=Path, default=VIDEO_PATH, help="Path to input video.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--min-area", type=float, default=90.0, help="Minimum contour area in pixels.")
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=0.05,
        help="Reject detections larger than this fraction of the frame area.",
    )
    parser.add_argument(
        "--max-persistent-overlap",
        type=float,
        default=0.35,
        help="Reject detections when too much of their area overlaps persistent-motion regions.",
    )
    parser.add_argument("--warmup-frames", type=int, default=30, help="Initial frames used to learn the background.")
    parser.add_argument(
        "--persistent-motion-threshold",
        type=float,
        default=0.18,
        help="Mask pixels that stay active above this ratio after warmup.",
    )
    parser.add_argument(
        "--persistent-motion-dilation",
        type=int,
        default=9,
        help="Dilation kernel size used when expanding persistent-motion areas.",
    )
    parser.add_argument(
        "--persistent-motion-update-interval",
        type=int,
        default=15,
        help="Recompute the persistent-motion mask every N frames after warmup.",
    )
    parser.add_argument("--min-track-frames", type=int, default=4, help="Minimum detections before showing a track.")
    parser.add_argument(
        "--min-track-displacement",
        type=float,
        default=35.0,
        help="Minimum net displacement in pixels before a track is treated as flight.",
    )
    parser.add_argument(
        "--max-track-persistent-ratio",
        type=float,
        default=0.5,
        help="Reject tracks that spend too much time inside persistent-motion regions.",
    )
    parser.add_argument(
        "--min-fast-track-frames",
        type=int,
        default=999,
        help="Minimum frames for a fast fly-by confirmation path.",
    )
    parser.add_argument(
        "--fast-flyby-width-height-ratio",
        type=float,
        default=9.0,
        help="Minimum width/height ratio for short horizontal or diagonal fly-bys.",
    )
    parser.add_argument(
        "--fast-flyby-min-displacement",
        type=float,
        default=999.0,
        help="Minimum net displacement in pixels for short fast fly-bys.",
    )
    parser.add_argument(
        "--show-provisional-flybys",
        action="store_true",
        default=True,
        help="Overlay 1-2 frame elongated motion candidates that are not yet stable tracks.",
    )
    parser.add_argument(
        "--provisional-flyby-min-area",
        type=float,
        default=350.0,
        help="Minimum contour area for provisional fly-by overlays.",
    )
    parser.add_argument(
        "--provisional-flyby-min-width-height-ratio",
        type=float,
        default=1.8,
        help="Minimum width/height ratio for provisional fly-by overlays.",
    )
    parser.add_argument(
        "--provisional-flyby-max-persistent-overlap",
        type=float,
        default=0.12,
        help="Maximum persistent-motion overlap for provisional fly-by overlays.",
    )
    parser.add_argument(
        "--provisional-min-frames",
        type=int,
        default=2,
        help="Minimum consecutive detections before showing a provisional F? track.",
    )
    parser.add_argument(
        "--thin-track-aspect",
        type=float,
        default=4.0,
        help="Aspect ratio threshold above which a thin blob gets relaxed area/dimension checks.",
    )
    parser.add_argument(
        "--thin-track-area-fraction",
        type=float,
        default=0.4,
        help="Fraction of min_area that a thin (high-aspect) blob must meet.",
    )
    parser.add_argument(
        "--show-mask",
        action="store_true",
        help="Overlay filtered motion mask (red), persistent vegetation zones (blue), and detection centroids (yellow).",
    )
    parser.add_argument(
        "--export-centroid-video",
        action="store_true",
        help="Export a binary video (black bg, white centroids) for downstream tracking.",
    )
    parser.add_argument(
        "--max-centroids-per-frame",
        type=int,
        default=12,
        help="Cap total centroids per frame (tracked first, then raw detection centroids).",
    )
    parser.add_argument(
        "--merge-centroids-distance",
        type=float,
        default=0.0,
        help="Merge centroids within this pixel distance (0 = disabled).",
    )
    parser.add_argument("--display", action="store_true", help="Show a live preview window while processing.")
    parser.add_argument(
        "--overlay-fast-tracks",
        type=Path,
        default=None,
        help="Path to bat_tracker events.csv. Overlays high-speed track centroids onto the original --input video.",
    )
    parser.add_argument(
        "--overlay-min-speed",
        type=float,
        default=300.0,
        help="Minimum speed (px/s) for a track to be overlaid with --overlay-fast-tracks.",
    )
    return parser.parse_args()


def _shape_passes(
    w: int, h: int,
    contour_area: float,
    min_area: float,
    max_area: float,
    thin_track_aspect: float,
    thin_track_area_fraction: float,
) -> bool:
    if w < 2 or h < 2:
        return False
    if contour_area > max_area:
        return False
    if contour_area < min_area:
        aspect_ratio = max(w / max(h, 1.0), h / max(w, 1.0))
        if aspect_ratio < thin_track_aspect or contour_area < min_area * thin_track_area_fraction:
            return False
    return True


def detections_from_mask(
    mask: np.ndarray,
    frame_shape: tuple[int, int, int],
    min_area: float,
    max_area_ratio: float,
    persistent_mask: np.ndarray | None,
    max_persistent_overlap: float,
    thin_track_aspect: float,
    thin_track_area_fraction: float,
) -> tuple[sv.Detections, list[tuple[float, float]]]:
    num_labels, labels, stats, raw_centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    frame_area = frame_shape[0] * frame_shape[1]
    max_area = frame_area * max_area_ratio

    boxes: list[list[float]] = []
    confidences: list[float] = []
    class_ids: list[int] = []
    centroids: list[tuple[float, float]] = []

    for label_idx in range(1, num_labels):
        left = int(stats[label_idx, cv2.CC_STAT_LEFT])
        top = int(stats[label_idx, cv2.CC_STAT_TOP])
        w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        area = float(stats[label_idx, cv2.CC_STAT_AREA])
        cx = float(raw_centroids[label_idx, 0])
        cy = float(raw_centroids[label_idx, 1])

        if not _shape_passes(w, h, area, min_area, max_area, thin_track_aspect, thin_track_area_fraction):
            continue

        if persistent_mask is not None:
            roi = persistent_mask[top : top + h, left : left + w]
            overlap_ratio = float(np.count_nonzero(roi)) / float(w * h)
            if overlap_ratio > max_persistent_overlap:
                continue

        boxes.append([float(left), float(top), float(left + w), float(top + h)])
        confidences.append(min(0.99, 0.5 + (area / max(min_area, 1.0)) * 0.05))
        class_ids.append(0)
        centroids.append((cx, cy))

    if not boxes:
        return sv.Detections.empty(), []

    dets = sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float32),
        confidence=np.asarray(confidences, dtype=np.float32),
        class_id=np.asarray(class_ids, dtype=int),
    )
    return dets, centroids


def prepare_mask(frame: np.ndarray, subtractor: cv2.BackgroundSubtractor, learning_rate: float) -> np.ndarray:
    fg_mask = subtractor.apply(frame, learningRate=learning_rate)
    _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)
    return fg_mask


def update_persistent_motion_mask(
    motion_hits: np.ndarray,
    observed_frames: int,
    threshold: float,
    dilation: int,
) -> np.ndarray:
    persistent = ((motion_hits / max(observed_frames, 1)) >= threshold).astype(np.uint8) * 255
    kernel_size = max(1, dilation)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    persistent = cv2.morphologyEx(persistent, cv2.MORPH_OPEN, kernel)
    persistent = cv2.dilate(persistent, kernel, iterations=1)
    return persistent


def mask_out_persistent_motion(mask: np.ndarray, persistent_mask: np.ndarray | None) -> np.ndarray:
    if persistent_mask is None:
        return mask
    return cv2.bitwise_and(mask, cv2.bitwise_not(persistent_mask))


def update_track_history(
    history: dict[int, dict[str, float | int]],
    tracked: sv.Detections,
    persistent_mask: np.ndarray | None,
) -> None:
    tracker_ids = tracked.tracker_id if tracked.tracker_id is not None else np.full(len(tracked), -1, dtype=int)
    for xyxy, tracker_id in zip(tracked.xyxy, tracker_ids):
        if tracker_id < 0:
            continue

        center_x = float((xyxy[0] + xyxy[2]) / 2.0)
        center_y = float((xyxy[1] + xyxy[3]) / 2.0)
        width = float(xyxy[2] - xyxy[0])
        height = float(xyxy[3] - xyxy[1])
        aspect_ratio = max(width / max(height, 1.0), height / max(width, 1.0))
        width_height_ratio = width / max(height, 1.0)
        persistent_hit = 0
        if persistent_mask is not None:
            px = int(np.clip(round(center_x), 0, persistent_mask.shape[1] - 1))
            py = int(np.clip(round(center_y), 0, persistent_mask.shape[0] - 1))
            persistent_hit = int(persistent_mask[py, px] > 0)
        state = history.get(int(tracker_id))
        if state is None:
            history[int(tracker_id)] = {
                "first_x": center_x,
                "first_y": center_y,
                "last_x": center_x,
                "last_y": center_y,
                "frames": 1,
                "total_path": 0.0,
                "persistent_hits": persistent_hit,
                "persistent_frames": 1 if persistent_mask is not None else 0,
                "max_aspect_ratio": aspect_ratio,
                "max_width_height_ratio": width_height_ratio,
            }
            continue

        prev_x = float(state["last_x"])
        prev_y = float(state["last_y"])
        state["total_path"] = float(state.get("total_path", 0.0)) + float(np.hypot(center_x - prev_x, center_y - prev_y))
        state["last_x"] = center_x
        state["last_y"] = center_y
        state["frames"] = int(state["frames"]) + 1
        state["persistent_hits"] = int(state["persistent_hits"]) + persistent_hit
        if persistent_mask is not None:
            state["persistent_frames"] = int(state["persistent_frames"]) + 1
        state["max_aspect_ratio"] = max(float(state["max_aspect_ratio"]), aspect_ratio)
        state["max_width_height_ratio"] = max(float(state["max_width_height_ratio"]), width_height_ratio)


def is_confirmed_flight(
    history: dict[int, dict[str, float | int]],
    tracker_id: int,
    min_track_frames: int,
    min_track_displacement: float,
    max_track_persistent_ratio: float,
    min_fast_track_frames: int,
    fast_flyby_width_height_ratio: float,
    fast_flyby_min_displacement: float,
) -> bool:
    state = history.get(tracker_id)
    if state is None:
        return False

    frames = int(state["frames"])
    if frames < min_track_frames:
        return False

    displacement = float(
        np.hypot(
            float(state["last_x"]) - float(state["first_x"]),
            float(state["last_y"]) - float(state["first_y"]),
        )
    )
    persistent_frames = int(state["persistent_frames"])
    persistent_ratio = 0.0
    if persistent_frames > 0:
        persistent_ratio = float(state["persistent_hits"]) / float(persistent_frames)
        if persistent_ratio > max_track_persistent_ratio:
            return False

    if frames >= min_track_frames and displacement >= min_track_displacement:
        return True

    max_width_height_ratio = float(state["max_width_height_ratio"])
    if (
        frames >= min_fast_track_frames
        and displacement >= fast_flyby_min_displacement
        and max_width_height_ratio >= fast_flyby_width_height_ratio
        and persistent_ratio <= max_track_persistent_ratio
    ):
        return True

    return False


def annotate_frame(
    frame: np.ndarray,
    tracked: sv.Detections,
    confirmed_ids: set[int],
    provisional_ids: set[int],
    history: dict[int, dict[str, float | int]],
) -> np.ndarray:
    annotated = frame.copy()
    tracker_ids = tracked.tracker_id if tracked.tracker_id is not None else np.full(len(tracked), -1, dtype=int)

    for xyxy, tracker_id in zip(tracked.xyxy.astype(int), tracker_ids):
        if tracker_id < 0:
            continue

        tid = int(tracker_id)
        x1, y1, x2, y2 = xyxy.tolist()

        if tid in confirmed_ids:
            color = (0, 255, 255)
            label = f"ID {tid}"
        elif tid in provisional_ids:
            color = (255, 255, 0)
            state = history.get(tid)
            frames = int(state["frames"]) if state else 0
            label = f"F? {tid} ({frames}f)"
        else:
            continue

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    return annotated


def classify_tracked_objects(
    tracked: sv.Detections,
    history: dict[int, dict[str, float | int]],
    min_track_frames: int,
    min_track_displacement: float,
    max_track_persistent_ratio: float,
    min_fast_track_frames: int,
    fast_flyby_width_height_ratio: float,
    fast_flyby_min_displacement: float,
    provisional_min_frames: int,
    provisional_min_width_height_ratio: float,
) -> tuple[set[int], set[int]]:
    tracker_ids_arr = tracked.tracker_id if tracked.tracker_id is not None else np.full(len(tracked), -1, dtype=int)
    confirmed: set[int] = set()
    provisional: set[int] = set()

    for tracker_id in tracker_ids_arr:
        if tracker_id < 0:
            continue
        tid = int(tracker_id)
        state = history.get(tid)
        if state is None:
            continue

        frames = int(state["frames"])
        if frames < 1:
            continue

        if is_confirmed_flight(
            history=history,
            tracker_id=tid,
            min_track_frames=min_track_frames,
            min_track_displacement=min_track_displacement,
            max_track_persistent_ratio=max_track_persistent_ratio,
            min_fast_track_frames=min_fast_track_frames,
            fast_flyby_width_height_ratio=fast_flyby_width_height_ratio,
            fast_flyby_min_displacement=fast_flyby_min_displacement,
        ):
            confirmed.add(tid)
        elif frames >= provisional_min_frames and float(state["max_width_height_ratio"]) >= provisional_min_width_height_ratio:
            provisional.add(tid)

    return confirmed, provisional


def collect_provisional_flybys(
    mask: np.ndarray,
    frame_shape: tuple[int, int, int],
    persistent_mask: np.ndarray | None,
    min_area: float,
    max_area_ratio: float,
    min_width_height_ratio: float,
    max_persistent_overlap: float,
) -> list[tuple[int, int, int, int]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = frame_shape[0] * frame_shape[1]
    max_area = frame_area * max_area_ratio
    boxes: list[tuple[int, int, int, int]] = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if w < 2 or h < 2:
            continue
        if (w / max(h, 1.0)) < min_width_height_ratio:
            continue

        overlap_ratio = 0.0
        if persistent_mask is not None:
            roi = persistent_mask[y : y + h, x : x + w]
            overlap_ratio = float(np.count_nonzero(roi)) / float(w * h)
        if overlap_ratio > max_persistent_overlap:
            continue

        boxes.append((x, y, x + w, y + h))

    return boxes


def _iou_any(box: tuple[int, int, int, int], others: np.ndarray, threshold: float) -> bool:
    if others.size == 0:
        return False
    x1, y1, x2, y2 = box
    area_a = (x2 - x1) * (y2 - y1)
    for other in others:
        xx1 = max(x1, int(other[0]))
        yy1 = max(y1, int(other[1]))
        xx2 = min(x2, int(other[2]))
        yy2 = min(y2, int(other[3]))
        if xx2 <= xx1 or yy2 <= yy1:
            continue
        inter = (xx2 - xx1) * (yy2 - yy1)
        area_b = max(1, int((other[2] - other[0]) * (other[3] - other[1])))
        union = area_a + area_b - inter
        if inter / max(union, 1) > threshold:
            return True
    return False


def overlay_provisional_flybys(
    frame: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    tracked_boxes: np.ndarray,
) -> np.ndarray:
    annotated = frame
    for box in boxes:
        if _iou_any(box, tracked_boxes, 0.2):
            continue

        x1, y1, x2, y2 = box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.putText(
            annotated,
            "F?",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return annotated


def overlay_mask(
    frame: np.ndarray,
    mask: np.ndarray,
    centroids: list[tuple[float, float]] | None = None,
    persistent_mask: np.ndarray | None = None,
    alpha: float = 0.5,
) -> np.ndarray:
    overlay = frame.copy()
    overlay[mask > 0] = (0, 0, 255)
    blended = cv2.addWeighted(frame, 1.0 - alpha, overlay, alpha, 0)
    if persistent_mask is not None:
        blended[persistent_mask > 0] = frame[persistent_mask > 0]
    if centroids:
        for cx, cy in centroids:
            cv2.circle(blended, (int(cx), int(cy)), 6, (0, 255, 255), -1)
    return blended


def main() -> int:
    args = parse_args()
    video_path = args.input
    output_dir = args.output_dir
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    output_dir.mkdir(exist_ok=True)
    stem = video_path.stem
    output_video = output_dir / f"{stem}.motion.tracked.mp4"
    output_mot = output_dir / f"{stem}.motion.mot.txt"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if not args.export_centroid_video:
        writer = cv2.VideoWriter(
            str(output_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

    centroid_writer = None
    if args.export_centroid_video:
        centroid_video = output_dir / f"{stem}.centroids.mp4"
        centroid_writer = cv2.VideoWriter(
            str(centroid_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
            isColor=False,
        )

    subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=32, detectShadows=False)
    tracker = ByteTrackTracker(
        high_conf_det_threshold=0.1,
        minimum_iou_threshold=0.1,
        minimum_consecutive_frames=1,
        lost_track_buffer=30,
        track_activation_threshold=0.1,
    )

    mot_lines: list[str] = []
    frame_index = 0
    track_history: dict[int, dict[str, float | int]] = {}
    motion_hits = np.zeros((height, width), dtype=np.uint16)
    persistent_mask: np.ndarray | None = None
    post_warmup_frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            learning_rate = 0.05 if frame_index < args.warmup_frames else 0.001
            raw_mask = prepare_mask(frame, subtractor, learning_rate)

            if frame_index >= args.warmup_frames:
                motion_hits[raw_mask > 0] += 1
                post_warmup_frames += 1
                if (
                    post_warmup_frames >= args.persistent_motion_update_interval
                    and post_warmup_frames % args.persistent_motion_update_interval == 0
                ):
                    persistent_mask = update_persistent_motion_mask(
                        motion_hits=motion_hits,
                        observed_frames=post_warmup_frames,
                        threshold=args.persistent_motion_threshold,
                        dilation=args.persistent_motion_dilation,
                    )

            mask = mask_out_persistent_motion(raw_mask, persistent_mask)
            detections, detection_centroids = detections_from_mask(
                mask,
                frame.shape,
                args.min_area,
                args.max_area_ratio,
                persistent_mask,
                args.max_persistent_overlap,
                args.thin_track_aspect,
                args.thin_track_area_fraction,
            )
            tracked = tracker.update(detections)
            update_track_history(track_history, tracked, persistent_mask)

            confirmed_ids, provisional_ids = classify_tracked_objects(
                tracked=tracked,
                history=track_history,
                min_track_frames=args.min_track_frames,
                min_track_displacement=args.min_track_displacement,
                max_track_persistent_ratio=args.max_track_persistent_ratio,
                min_fast_track_frames=args.min_fast_track_frames,
                fast_flyby_width_height_ratio=args.fast_flyby_width_height_ratio,
                fast_flyby_min_displacement=args.fast_flyby_min_displacement,
                provisional_min_frames=args.provisional_min_frames,
                provisional_min_width_height_ratio=args.provisional_flyby_min_width_height_ratio,
            )

            tracker_ids = tracked.tracker_id if tracked.tracker_id is not None else np.full(len(tracked), -1, dtype=int)
            for xyxy, confidence, tracker_id in zip(
                tracked.xyxy,
                tracked.confidence if tracked.confidence is not None else np.ones(len(tracked), dtype=np.float32),
                tracker_ids,
            ):
                if int(tracker_id) not in confirmed_ids:
                    continue

                x1, y1, x2, y2 = xyxy.tolist()
                width_box = x2 - x1
                height_box = y2 - y1
                mot_lines.append(
                    f"{frame_index + 1},{int(tracker_id)},{x1:.2f},{y1:.2f},{width_box:.2f},{height_box:.2f},{float(confidence):.4f},-1,-1,-1"
                )

            confirmed_indices = [
                index
                for index, tracker_id in enumerate(tracker_ids)
                if int(tracker_id) in confirmed_ids
            ]
            provisional_indices = [
                index
                for index, tracker_id in enumerate(tracker_ids)
                if int(tracker_id) in provisional_ids
            ]
            tracked_drawn = np.concatenate(
                [tracked[confirmed_indices].xyxy, tracked[provisional_indices].xyxy]
            ) if (confirmed_indices or provisional_indices) else np.empty((0, 4), dtype=np.float32)

            if args.show_mask:
                annotated = overlay_mask(frame, mask, detection_centroids, persistent_mask)
            else:
                annotated = annotate_frame(frame, tracked, confirmed_ids, provisional_ids, track_history)
                if args.show_provisional_flybys:
                    provisional_boxes = collect_provisional_flybys(
                        mask=mask,
                        frame_shape=frame.shape,
                        persistent_mask=persistent_mask,
                        min_area=args.provisional_flyby_min_area,
                        max_area_ratio=args.max_area_ratio,
                        min_width_height_ratio=args.provisional_flyby_min_width_height_ratio,
                        max_persistent_overlap=args.provisional_flyby_max_persistent_overlap,
                    )
                    annotated = overlay_provisional_flybys(annotated, provisional_boxes, tracked_drawn)
            if writer is not None:
                writer.write(annotated)
            if centroid_writer is not None:
                centroid_frame = np.zeros((height, width), dtype=np.uint8)
                drawn: set[tuple[int, int]] = set()

                for xyxy, t_id in zip(tracked.xyxy, tracker_ids):
                    if len(drawn) >= args.max_centroids_per_frame:
                        break
                    tid = int(t_id)
                    if tid < 0:
                        continue
                    state = track_history.get(tid)
                    if state is None or int(state["frames"]) < 3:
                        continue
                    disp = float(np.hypot(
                        float(state["last_x"]) - float(state["first_x"]),
                        float(state["last_y"]) - float(state["first_y"]),
                    ))
                    frames = int(state["frames"])
                    if disp < 5.0:
                        continue
                    if frames >= 5 and disp < max(30.0, float(frames) * 6.0):
                        continue
                    cx = int((xyxy[0] + xyxy[2]) / 2)
                    cy = int((xyxy[1] + xyxy[3]) / 2)
                    key = (cx, cy)
                    if key in drawn:
                        continue
                    drawn.add(key)
                    cv2.circle(centroid_frame, key, 5, 255, -1)

                if detection_centroids and len(drawn) < args.max_centroids_per_frame:
                    areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in detections.xyxy]
                    ranked = sorted(zip(detection_centroids, areas), key=lambda t: t[1], reverse=True)
                    for (cx, cy), _ in ranked:
                        if len(drawn) >= args.max_centroids_per_frame:
                            break
                        key = (int(cx), int(cy))
                        if key in drawn:
                            continue
                        drawn.add(key)
                        cv2.circle(centroid_frame, key, 5, 255, -1)

                if args.merge_centroids_distance > 0 and len(drawn) > 1:
                    points = list(drawn)
                    clusters: list[list[tuple[int, int]]] = []
                    used = [False] * len(points)
                    for i in range(len(points)):
                        if used[i]:
                            continue
                        cluster = [points[i]]
                        used[i] = True
                        for j in range(i + 1, len(points)):
                            if used[j]:
                                continue
                            if np.hypot(points[i][0] - points[j][0], points[i][1] - points[j][1]) <= args.merge_centroids_distance:
                                cluster.append(points[j])
                                used[j] = True
                        clusters.append(cluster)

                    centroid_frame.fill(0)
                    for cluster in clusters:
                        cx = int(round(sum(p[0] for p in cluster) / len(cluster)))
                        cy = int(round(sum(p[1] for p in cluster) / len(cluster)))
                        cv2.circle(centroid_frame, (cx, cy), 5, 255, -1)

                centroid_writer.write(centroid_frame)

            if args.display:
                cv2.imshow("motion tracking", annotated)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            frame_index += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if centroid_writer is not None:
            centroid_writer.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    output_mot.write_text("\n".join(mot_lines) + ("\n" if mot_lines else ""), encoding="utf-8")
    print(f"Processed {frame_index} frames")
    if writer is not None:
        print(f"Video: {output_video}")
    print(f"MOT: {output_mot}")
    print(f"Tracks written: {len(mot_lines)}")
    if centroid_writer is not None:
        print(f"Centroid video: {centroid_video}")

    if args.overlay_fast_tracks:
        overlay_fast_tracks_on_video(
            events_csv=args.overlay_fast_tracks,
            input_video=video_path,
            output_dir=output_dir,
            min_speed=args.overlay_min_speed,
        )
    return 0


def overlay_fast_tracks_on_video(
    events_csv: Path,
    input_video: Path,
    output_dir: Path,
    min_speed: float = 300.0,
) -> None:
    import csv as csv_module

    tracks_csv = events_csv.parent / "tracks.csv"
    if not tracks_csv.exists():
        print(f"WARNING: tracks.csv not found at {tracks_csv}, skipping overlay")
        return

    fast_ids: set[str] = set()
    with open(events_csv) as f:
        for row in csv_module.DictReader(f):
            if float(row.get("mean_speed_px_sec", 0)) >= min_speed:
                fast_ids.add(row["track_id"])

    if not fast_ids:
        print(f"No tracks with speed >= {min_speed} px/s")
        return

    frames_map: dict[int, list[tuple[int, int, str]]] = {}
    with open(tracks_csv) as f:
        for row in csv_module.DictReader(f):
            tid = row["track_id"]
            if tid not in fast_ids:
                continue
            frame = int(row["frame"])
            x = int(float(row["x"]))
            y = int(float(row["y"]))
            frames_map.setdefault(frame, []).append((x, y, tid))

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        print(f"WARNING: cannot open {input_video}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = output_dir / f"{input_video.stem}.fast_tracks_overlay.mp4"
    writer_out = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pts = frames_map.get(frame_idx, [])
        for x, y, tid in pts:
            cv2.circle(frame, (x, y), 8, (0, 255, 255), -1)
            cv2.putText(frame, tid, (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2, cv2.LINE_AA)
        writer_out.write(frame)
        frame_idx += 1

    cap.release()
    writer_out.release()
    print(f"Fast-track overlay video: {out_path}")
    print(f"  {len(fast_ids)} tracks with speed >= {min_speed} px/s")


if __name__ == "__main__":
    raise SystemExit(main())
