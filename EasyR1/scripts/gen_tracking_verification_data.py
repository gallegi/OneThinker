#!/usr/bin/env python3
"""
Generate training data for the tracking verification RL task.

Takes the output of `sam3/sam3/vlm/collect_training_data.py` (all_sequences_data.json)
and produces a training JSON file compatible with EasyR1's RLHFDataset.

Supports both:
  - SA-V validation format: JPEG frames in folders (--frames_root)
  - SA-V training format: MP4 videos (video_path stored in collected data)

Each training sample consists of:
  - N context images (frames with GREEN bbox around the correctly-tracked target)
  - 1 query image (current frame with RED bbox around SAM3's prediction, or no bbox if SAM3 didn't predict)

The images are saved to disk with bbox overlays drawn on them.

Usage (JPEG format):
    python gen_tracking_verification_data.py \
        --collected_data /path/to/all_sequences_data.json \
        --frames_root /path/to/dataset/JPEGImages \
        --output_dir /path/to/output

Usage (MP4 format - video_path is read from collected data):
    python gen_tracking_verification_data.py \
        --collected_data /path/to/all_sequences_data.json \
        --output_dir /path/to/output

Usage (reappearance-only mode - for fine-tuning on reappearance detection):
    python gen_tracking_verification_data.py \
        --collected_data /path/to/all_sequences_data.json \
        --output_dir /path/to/output \
        --reappearance_only \
"""

import argparse
import json
import logging
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image as PILImage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ===================== Video frame loading =====================

class VideoFrameLoader:
    """Load specific frames from MP4 videos with caching."""

    def __init__(self):
        self._cache = {}  # {video_path: {frame_idx: np.ndarray (RGB)}}
        self._caps = {}   # {video_path: cv2.VideoCapture}

    def _get_cap(self, video_path: str) -> Optional[cv2.VideoCapture]:
        if video_path not in self._caps:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                logger.warning(f"Could not open video: {video_path}")
                return None
            self._caps[video_path] = cap
        return self._caps[video_path]

    def get_frame(self, video_path: str, frame_idx: int) -> Optional[np.ndarray]:
        """Load a specific frame from a video file (returns RGB numpy array)."""
        # Check cache first
        if video_path in self._cache and frame_idx in self._cache[video_path]:
            return self._cache[video_path][frame_idx].copy()

        cap = self._get_cap(video_path)
        if cap is None:
            return None

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            logger.warning(f"Could not read frame {frame_idx} from {video_path}")
            return None

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Cache the frame
        if video_path not in self._cache:
            self._cache[video_path] = {}
        self._cache[video_path][frame_idx] = frame_rgb.copy()

        return frame_rgb

    def preload_frames(self, video_path: str, frame_indices: List[int]) -> None:
        """Preload multiple frames from a video for efficiency (sequential read)."""
        if not frame_indices:
            return

        cap = self._get_cap(video_path)
        if cap is None:
            return

        if video_path not in self._cache:
            self._cache[video_path] = {}

        # Sort for sequential access
        for idx in sorted(set(frame_indices)):
            if idx in self._cache[video_path]:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                self._cache[video_path][idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def clear_cache(self, video_path: Optional[str] = None) -> None:
        """Clear cached frames (for a specific video or all)."""
        if video_path:
            self._cache.pop(video_path, None)
        else:
            self._cache.clear()

    def close(self) -> None:
        """Release all video captures."""
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()
        self._cache.clear()


# Global video frame loader instance
_video_loader = VideoFrameLoader()


# ===================== Bbox utilities =====================

def scale_bbox(bbox: List[int], scale: float) -> List[int]:
    """Scale a bbox [x1, y1, x2, y2] by a uniform factor."""
    return [int(v * scale) for v in bbox]

def resize_bbox(bbox: List[int], original_size: Tuple[int, int], new_size: Tuple[int, int]) -> List[int]:
    """Resize a bbox from original image size to new image size."""
    if not bbox or len(bbox) != 4:
        return [0, 0, 0, 0]
    orig_w, orig_h = original_size
    new_w, new_h = new_size
    x_scale = new_w / orig_w
    y_scale = new_h / orig_h
    x1, y1, x2, y2 = bbox
    return [
        int(x1 * x_scale),
        int(y1 * y_scale),
        int(x2 * x_scale),
        int(y2 * y_scale),
    ]


def compute_bbox_iou(box1: List[int], box2: List[int]) -> float:
    """Compute 2D bounding box IoU."""
    if not box1 or not box2 or len(box1) != 4 or len(box2) != 4:
        return 0.0
    try:
        x1, y1, x2, y2 = map(float, box1)
        X1, Y1, X2, Y2 = map(float, box2)
    except Exception:
        return 0.0
    inter_x1, inter_y1 = max(x1, X1), max(y1, Y1)
    inter_x2, inter_y2 = min(x2, X2), min(y2, Y2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area1 = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area2 = max(0.0, X2 - X1) * max(0.0, Y2 - Y1)
    union = area1 + area2 - inter_area
    return inter_area / union if union > 1e-12 else 0.0


# ===================== Drawing utilities =====================

def draw_bbox_outline(
    frame: np.ndarray,
    bbox: List[int],
    color: Tuple[int, int, int],
    thickness: int = 3,
) -> np.ndarray:
    """
    Draw a bounding box outline on a frame (no fill).
    
    Only draws the border so visual features inside the box are preserved,
    similar to SecVOS's contour-based annotation approach.
    
    NOTE: This function works on RGB arrays. cv2.rectangle writes the color
    tuple directly into the array channels without any color space conversion,
    so passing an RGB tuple to an RGB array produces the correct result.
    The result is saved via PIL (which expects RGB), NOT via cv2.imwrite.
    
    Args:
        frame: RGB image (H, W, 3)
        bbox: [x1, y1, x2, y2] in pixels
        color: RGB tuple (e.g. (255, 0, 0) = red, (0, 255, 0) = green)
        thickness: Border thickness
    
    Returns:
        Frame with outline drawn (RGB)
    """
    frame_out = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = frame_out.shape[:2]
    
    # Clamp to image bounds
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    
    if x2 <= x1 or y2 <= y1:
        return frame_out
    
    # cv2.rectangle writes values directly to channels — no BGR conversion.
    # Since frame is RGB and we pass RGB color, the output is correct RGB.
    cv2.rectangle(frame_out, (x1, y1), (x2, y2), color, thickness)
    
    return frame_out


def _compute_resize_dims(
    orig_w: int, orig_h: int, max_dim: int
) -> Tuple[int, int]:
    """Compute new (width, height) that fits within max_dim preserving aspect ratio."""
    if max(orig_w, orig_h) <= max_dim:
        return orig_w, orig_h
    scale = max_dim / max(orig_w, orig_h)
    return int(orig_w * scale), int(orig_h * scale)


def _load_frame_as_rgb(frame_source: Union[str, np.ndarray]) -> Optional[np.ndarray]:
    """Load a frame from file path or numpy array, returning RGB numpy array."""
    if isinstance(frame_source, str):
        frame = cv2.imread(frame_source)
        if frame is None:
            logger.warning(f"Could not read frame: {frame_source}")
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    elif isinstance(frame_source, np.ndarray):
        return frame_source.copy()
    else:
        logger.warning(f"Unsupported frame_source type: {type(frame_source)}")
        return None


def save_overlay_image(
    frame_source: Union[str, np.ndarray],
    bbox: Optional[List[int]],
    color: Tuple[int, int, int],
    output_path: str,
    resize: Optional[int] = None,
) -> bool:
    """Load a frame (from path or numpy array), optionally draw bbox overlay, and save.

    Args:
        frame_source: Either a file path (str) or an RGB numpy array.
        bbox: [x1, y1, x2, y2] in pixels, or None to save without bbox.
        color: RGB color tuple (ignored if bbox is None).
        output_path: Where to save the overlay image.
        resize: Optional max dimension — resizes so longest side = resize,
                preserving aspect ratio (no squishing).
    """
    frame_rgb = _load_frame_as_rgb(frame_source)
    if frame_rgb is None:
        return False

    if resize is not None:
        orig_h, orig_w = frame_rgb.shape[:2]
        new_w, new_h = _compute_resize_dims(orig_w, orig_h, resize)
        if (new_w, new_h) != (orig_w, orig_h):
            frame_rgb = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            if bbox is not None:
                bbox = resize_bbox(bbox, (orig_w, orig_h), (new_w, new_h))

    if bbox is not None:
        frame_out = draw_bbox_outline(frame_rgb, bbox, color)
    else:
        frame_out = frame_rgb

    # Save as JPEG
    pil_img = PILImage.fromarray(frame_out)
    pil_img.save(output_path, quality=90)
    return True


# ===================== Prompt template =====================

PROMPT_TEMPLATE = (
    "{image_tokens}\n"
    "You are analyzing a video object tracking task.\n\n"
    "FRAME SEQUENCE:\n"
    "- Frames 1-{num_context} (context frames): Show the TARGET OBJECT with a GREEN bounding box.\n"
    "- Frame {total} (the last frame): Shows the tracker's current prediction with a RED bounding box "
    "(or no box if the tracker lost the object). The RED box may be wrong.\n\n"
    "TASK:\n"
    "Determine if the TARGET OBJECT is visible in the last frame, and output its correct bounding box.\n"
    "Please think step by step, putting your thinking process "
    "within <think>...</think> tags, then give your final answer "
    "within <answer>...</answer> tags, output a json with keys: \n"
    "- visible (bool): whether the TARGET OBJECT is visible in the last frame.\n"
    "- box_2d (List[int]): [x1, y1, x2, y2] coordinates of the correct bounding box for the object in the final frame.\n"
    "If the object is not visible, output [0,0,0,0] for box_2d.\n"
    "Example (object is visible):\n<answer>{{\"visible\": true, \"box_2d\": [120, 45, 350, 280]}}</answer>\n"
    "Example (object is not visible):\n<answer>{{\"visible\": false, \"box_2d\": [0, 0, 0, 0]}}</answer>\n"
)


# ===================== Frame loading =====================

def get_frame_path(frames_root: str, sequence_id: str, frame_idx: int) -> str:
    """Get the path to a video frame (JPEG folder format)."""
    # Common patterns: JPEGImages/{seq_id}/{frame:05d}.jpg or {frame:06d}.jpg
    seq_dir = os.path.join(frames_root, sequence_id)
    if not os.path.isdir(seq_dir):
        return ""
    
    # Try common naming patterns
    for pattern in [f"{frame_idx:05d}.jpg", f"{frame_idx:06d}.jpg",
                    f"{frame_idx:05d}.png", f"{frame_idx:06d}.png"]:
        path = os.path.join(seq_dir, pattern)
        if os.path.exists(path):
            return path
    
    # Fallback: list directory and match by frame number in filename
    frame_files = sorted([
        f for f in os.listdir(seq_dir)
        if f.endswith(('.jpg', '.png', '.jpeg'))
    ])
    for fname in frame_files:
        # Extract number from filename (e.g., "00100.jpg" → 100)
        stem = os.path.splitext(fname)[0]
        try:
            if int(stem) == frame_idx:
                return os.path.join(seq_dir, fname)
        except ValueError:
            continue
    
    return ""


def load_frame(
    frame_idx: int,
    frames_root: Optional[str],
    sequence_id: str,
    video_path: Optional[str],
) -> Optional[Union[str, np.ndarray]]:
    """Load a frame from either JPEG folder or MP4 video.

    Returns:
        - file path (str) if loading from JPEG folder
        - RGB numpy array if loading from video
        - None if loading failed
    """
    if video_path and os.path.exists(video_path):
        # Load from MP4 video
        frame = _video_loader.get_frame(video_path, frame_idx)
        return frame  # np.ndarray (RGB) or None
    elif frames_root:
        # Load from JPEG folder
        path = get_frame_path(frames_root, sequence_id, frame_idx)
        return path if path else None
    else:
        logger.warning(f"No frame source available for {sequence_id} frame {frame_idx}")
        return None


def find_correct_context_frames(
    obj_frames: List[Dict],
    target_frame_idx: int,
    num_context: int,
    min_iou: float = 0.75,
) -> List[Dict]:
    """
    Find N frames where tracking was correct to use as context.
    Uses the last N frames before the target frame (to capture scene changes).
    Never uses frames after the target frame.

    Args:
        min_iou: Minimum IoU to consider a frame as "correct" for context.
                 Should be higher than the failure detection threshold to ensure
                 context frames show tight, accurate bounding boxes.
    """
    # Find all correct frames BEFORE the target frame
    candidates = []
    for f in obj_frames:
        if f["frame_idx"] >= target_frame_idx:  # Only frames before (never after)
            continue
        if not f.get("is_correct", False):
            continue
        if not f.get("has_gt", False):
            continue
        if f.get("iou", 0.0) < min_iou:
            continue
        if f.get("pred_bbox") is None or f.get("gt_bbox") is None:
            continue
        candidates.append(f)

    if not candidates:
        return []

    # Sort by frame_idx to get temporal order
    candidates = sorted(candidates, key=lambda x: x["frame_idx"])
    
    # Take the last N frames before the failure
    if len(candidates) <= num_context:
        return candidates
    
    return candidates[-num_context:]


def find_reappearance_context_frames(
    obj_frames: List[Dict],
    obj_data: Dict,
    failure_frame_idx: int,
    occlusion_id: Optional[int],
    num_before_occlusion: int = 4,
    num_during_occlusion: int = 1,
    min_iou: float = 0.75,
) -> List[Dict]:
    """
    Find context frames for reappearance failures:
    - First frame (initial appearance)
    - Last N frames before occlusion (to see scene changes)
    - Optional: 1-2 frames during occlusion
    
    Args:
        obj_frames: All frames for this object
        obj_data: Object data containing occlusions list
        failure_frame_idx: Frame where reappearance failure occurred
        occlusion_id: ID of the occlusion that just ended (if available)
        num_before_occlusion: Number of frames to take before occlusion (default 4)
        num_during_occlusion: Number of frames during occlusion (default 1, set to 0 to disable)
        min_iou: Minimum IoU for correct frames
    """
    context = []
    
    # 1. First frame (initial appearance)
    first_frame = None
    for f in obj_frames:
        if f.get("is_correct", False) and f.get("has_gt", False) and f.get("iou", 0.0) >= min_iou:
            if f.get("pred_bbox") and f.get("gt_bbox"):
                first_frame = f
                break
    
    if first_frame:
        context.append(first_frame)
    
    # 2. Find the occlusion that just ended (if occlusion_id provided)
    occlusion_start = None
    occlusion_end = None
    if occlusion_id is not None:
        occlusions = obj_data.get("occlusions", [])
        for occ in occlusions:
            if occ.get("occlusion_id") == occlusion_id:
                occlusion_start = occ.get("start_frame")
                occlusion_end = occ.get("end_frame")
                break
    
    # If no occlusion_id, find the most recent occlusion ending at or before the failure frame
    if occlusion_start is None:
        occlusions = obj_data.get("occlusions", [])
        best_occ = None
        for occ in occlusions:
            end_frame = occ.get("end_frame")
            if end_frame is not None and end_frame <= failure_frame_idx:
                if best_occ is None or end_frame > best_occ.get("end_frame", -1):
                    best_occ = occ
        if best_occ is not None:
            occlusion_start = best_occ.get("start_frame")
            occlusion_end = best_occ.get("end_frame")
            occlusion_id = best_occ.get("occlusion_id")
    
    # 3. Last N frames before occlusion
    if occlusion_start is not None:
        frames_before = [
            f for f in obj_frames
            if f["frame_idx"] < occlusion_start
            and f.get("is_correct", False)
            and f.get("has_gt", False)
            and f.get("iou", 0.0) >= min_iou
            and f.get("pred_bbox") and f.get("gt_bbox")
        ]
        if frames_before:
            # Take last num_before_occlusion frames
            frames_before = sorted(frames_before, key=lambda x: x["frame_idx"])
            last_before = frames_before[-num_before_occlusion:]
            for f in last_before:
                if f not in context:
                    context.append(f)
    
    # 4. Optional: frames during occlusion (no bbox — object is hidden)
    #    These show the scene while the object is occluded, giving temporal context.
    #    Use exclusive end: end_frame is the reappearance frame (object visible again).
    if num_during_occlusion > 0 and occlusion_start is not None and occlusion_end is not None:
        frames_during = [
            f for f in obj_frames
            if occlusion_start <= f["frame_idx"] < occlusion_end
        ]
        if frames_during:
            # Take evenly spaced frames during occlusion
            if len(frames_during) <= num_during_occlusion:
                selected_during = frames_during
            else:
                indices = np.linspace(0, len(frames_during) - 1, num_during_occlusion, dtype=int)
                selected_during = [frames_during[i] for i in indices]
            
            for f in selected_during:
                if f not in context:
                    # Shallow copy so we can mark it without mutating the original
                    f_copy = dict(f)
                    f_copy["_during_occlusion"] = True
                    context.append(f_copy)
    
    # Sort by frame_idx to maintain temporal order
    context = sorted(context, key=lambda x: x["frame_idx"])
    
    return context


def generate_samples_for_object(
    sequence_id: str,
    obj_id: int,
    obj_data: Dict,
    frames_root: Optional[str],
    video_path: Optional[str],
    output_images_dir: str,
    num_context_frames: int,
    max_incorrect_samples: int,
    correct_ratio: float,
    correct_iou_threshold: float,
    resize: Optional[int],
    reappearance_only: bool = False,
) -> List[Dict]:
    """Generate training samples for one object in one sequence.

    Supports both JPEG folder format (frames_root) and MP4 video format (video_path).

    Args:
        correct_iou_threshold: Minimum IoU for a frame to be used as context or
            labeled CORRECT. Higher than the failure detection threshold (0.5) to
            ensure clean training signal — context frames show tight bboxes and
            CORRECT labels are only given to genuinely well-tracked frames.
    """

    obj_frames = obj_data.get("frames", [])
    if len(obj_frames) < num_context_frames + 1:
        return []

    GREEN = (0, 255, 0)
    RED = (255, 0, 0)

    samples = []

    # Preload needed frames from video for efficiency
    if video_path and os.path.exists(video_path):
        all_frame_indices = [f["frame_idx"] for f in obj_frames]
        failure_indices = [f["frame_idx"] for f in obj_data.get("failure_frames", [])]
        _video_loader.preload_frames(video_path, list(set(all_frame_indices + failure_indices)))

    # Get original frame dimensions (handles both JPEG path and numpy array)
    first_frame_source = load_frame(obj_frames[0]["frame_idx"], frames_root, sequence_id, video_path)
    if first_frame_source is None:
        return []
    first_frame_rgb = _load_frame_as_rgb(first_frame_source)
    if first_frame_rgb is None:
        return []
    frame_orig_size = (first_frame_rgb.shape[1], first_frame_rgb.shape[0])  # (width, height)

    # Compute resized dimensions (preserving aspect ratio)
    if resize:
        resized_size = _compute_resize_dims(frame_orig_size[0], frame_orig_size[1], resize)
    else:
        resized_size = frame_orig_size

    # ---- INCORRECT samples: frames where SAM3 failed ----
    failure_frames = obj_data.get("failure_frames", [])
    
    # Separate reappearance vs other failures
    reapp_failures = [f for f in failure_frames if f.get("is_at_reappearance", False)]
    other_failures = [f for f in failure_frames if not f.get("is_at_reappearance", False)]
    random.shuffle(other_failures)
    
    if reappearance_only:
        # Only reappearance failures — skip drift/scale/other errors entirely
        selected_failures = reapp_failures[:max_incorrect_samples]
    else:
        # Take all reappearance failures first, then fill remaining slots with others
        selected_failures = reapp_failures.copy()
        remaining = max_incorrect_samples - len(selected_failures)
        if remaining > 0:
            selected_failures.extend(other_failures[:remaining])

    for failure in selected_failures:
        frame_idx = failure["frame_idx"]
        pred_bbox = failure.get("pred_bbox")  # None when SAM3 didn't predict (missed detection)
        gt_bbox = failure.get("gt_bbox")  # None when object is not visible (false positive)

        # Skip "both none" frames — no GT and no prediction is a correct outcome,
        # not a failure. The collector shouldn't produce these, but guard anyway.
        if pred_bbox is None and gt_bbox is None:
            continue

        is_reappearance = failure.get("is_at_reappearance", False)
        object_not_present = (gt_bbox is None)
        failure_type = failure['failure_type']

        # Find context frames
        # For reappearance failures, use special context selection (first frame + last before occlusion)
        if is_reappearance:
            occlusion_id = failure.get("occlusion_id")
            context = find_reappearance_context_frames(
                obj_frames=obj_frames,
                obj_data=obj_data,
                failure_frame_idx=frame_idx,
                occlusion_id=occlusion_id,
                num_before_occlusion=4,
                num_during_occlusion=1,  # 1 frame during occlusion (no bbox, shows scene)
                min_iou=correct_iou_threshold,
            )
        else:
            # Regular failures: use evenly-spread context
            context = find_correct_context_frames(
                obj_frames, frame_idx, num_context_frames, min_iou=correct_iou_threshold,
            )
        
        # Remove any context frame at the same frame_idx as the query
        # (can happen when query is during occlusion and picked as context too)
        context = [c for c in context if c["frame_idx"] != frame_idx]

        if len(context) < max(1, num_context_frames // 2):
            continue  # Not enough context

        # Create overlay images
        sample_id = f"{sequence_id}_obj{obj_id}_f{frame_idx}_incorrect_{failure_type}"
        image_paths = []
        success = True

        # Context frames (green bbox using GT bbox, or no bbox during occlusion)
        has_occlusion_frame = False
        for ci, ctx_frame in enumerate(context):
            ctx_frame_idx = ctx_frame["frame_idx"]
            is_occlusion_frame = ctx_frame.get("_during_occlusion", False)

            if is_occlusion_frame:
                ctx_bbox = None  # No bbox — object is hidden
                has_occlusion_frame = True
            else:
                ctx_bbox = ctx_frame.get("gt_bbox") or ctx_frame.get("pred_bbox")
                if ctx_bbox is None:
                    success = False
                    break

            frame_source = load_frame(ctx_frame_idx, frames_root, sequence_id, video_path)
            if frame_source is None:
                success = False
                break

            out_name = f"{sample_id}_ctx{ci}.jpg"
            out_path = os.path.join(output_images_dir, out_name)
            if not save_overlay_image(frame_source, ctx_bbox, GREEN, out_path, resize):
                success = False
                break

            image_paths.append(out_name)

        if not success:
            continue

        # Query frame (red bbox using pred_bbox, or no bbox if SAM3 didn't predict)
        frame_source = load_frame(frame_idx, frames_root, sequence_id, video_path)
        if frame_source is None:
            continue

        out_name = f"{sample_id}_query.jpg"
        out_path = os.path.join(output_images_dir, out_name)
        if not save_overlay_image(frame_source, pred_bbox, RED, out_path, resize):
            continue

        image_paths.append(out_name)

        # Build training sample
        num_images = len(image_paths)
        image_tokens = "<image>" * num_images

        prompt = PROMPT_TEMPLATE.format(
            image_tokens=image_tokens,
            num_context=num_images - 1,
            total=num_images,
        )

        # Build GT answer
        if gt_bbox is None:
            gt = json.dumps({"visible": False, "box_2d": [0, 0, 0, 0]})
        else:
            answer_gt_bbox = resize_bbox(gt_bbox, frame_orig_size, resized_size) if resize else gt_bbox
            gt = json.dumps({"visible": True, "box_2d": answer_gt_bbox})
        
        # Store IoU for visualization/debugging (computed in original coords)
        mask_iou = failure.get("iou", 0.0)
        bbox_iou = compute_bbox_iou(pred_bbox, gt_bbox) if pred_bbox and gt_bbox else 0.0

        samples.append({
            "prompt": prompt,
            "images": image_paths,
            "answer": gt,
            "data_type": "image",
            "problem_type": "tracking_verification",
            "problem_reserved_text": prompt,
            "problem_id": f"{sequence_id}_obj{obj_id}",
            "_mask_iou": mask_iou,  # Metadata for viz
            "_bbox_iou": bbox_iou,   # Metadata for viz
            "_is_reappearance": is_reappearance,  # Track if this is a reappearance failure
            "_object_not_present": object_not_present,  # Track false-positive during occlusion
            "is_sam3_correct": False,
            "failure_type": failure_type,
        })

    # ---- CORRECT samples ----
    num_correct = max(1, int(len(samples) * correct_ratio / max(0.01, 1.0 - correct_ratio)))

    if reappearance_only:
        # Only pick correct frames shortly after reappearance (post-occlusion).
        # These are frames where SAM3 correctly re-identified the object after it
        # reappeared, paired with the same pre-occlusion context so the model sees
        # both successful and failed reappearances.
        #
        # NOTE: obj_frames doesn't store is_at_reappearance, so we infer it from
        # the occlusions list: a frame is "at reappearance" if it falls within
        # REAPP_WINDOW frames after an occlusion end_frame.
        REAPP_WINDOW = 5
        occlusions = obj_data.get("occlusions", [])
        reapp_candidates = []
        for f in obj_frames:
            if not (f.get("is_correct", False) and f.get("has_gt", False)
                    and f.get("pred_bbox") is not None
                    and f.get("iou", 0.0) >= correct_iou_threshold):
                continue
            # Check if this frame is within REAPP_WINDOW of any occlusion end.
            # Pick the nearest (most recent) occlusion end_frame, not the first.
            fidx = f["frame_idx"]
            best_occ = None
            best_dist = REAPP_WINDOW + 1
            for occ in occlusions:
                end_frame = occ.get("end_frame")
                if end_frame is not None and 0 <= fidx - end_frame <= REAPP_WINDOW:
                    dist = fidx - end_frame
                    if dist < best_dist:
                        best_dist = dist
                        best_occ = occ
            if best_occ is not None:
                reapp_candidates.append((f, best_occ.get("occlusion_id")))

        random.shuffle(reapp_candidates)
        correct_to_process = reapp_candidates[:num_correct]
    else:
        # Generic: any correctly-tracked frame
        correct_frames = [
            f for f in obj_frames
            if f.get("is_correct", False) and f.get("has_gt", False)
            and f.get("pred_bbox") is not None
            and f.get("iou", 0.0) >= correct_iou_threshold
        ]
        random.shuffle(correct_frames)
        correct_to_process = [(f, None) for f in correct_frames[:num_correct]]

    for cf, occ_id in correct_to_process:
        frame_idx = cf["frame_idx"]
        pred_bbox = cf["pred_bbox"]
        gt_bbox = cf.get("gt_bbox")

        # Use reappearance context (pre-occlusion + during-occlusion frames)
        # so the model sees the same visual pattern for both CORRECT and INCORRECT
        if reappearance_only:
            context = find_reappearance_context_frames(
                obj_frames=obj_frames,
                obj_data=obj_data,
                failure_frame_idx=frame_idx,
                occlusion_id=occ_id,
                num_before_occlusion=4,
                num_during_occlusion=1,  # 1 frame during occlusion (no bbox, shows scene)
                min_iou=correct_iou_threshold,
            )
        else:
            context = find_correct_context_frames(
                obj_frames, frame_idx, num_context_frames, min_iou=correct_iou_threshold,
            )

        if len(context) < max(1, num_context_frames // 2):
            continue

        sample_id = f"{sequence_id}_obj{obj_id}_f{frame_idx}_correct"
        image_paths = []
        success = True

        # Context frames (green bbox, or no bbox during occlusion)
        has_occlusion_frame = False
        for ci, ctx_frame in enumerate(context):
            ctx_frame_idx = ctx_frame["frame_idx"]
            is_occlusion_frame = ctx_frame.get("_during_occlusion", False)

            if is_occlusion_frame:
                ctx_bbox = None  # No bbox — object is hidden
                has_occlusion_frame = True
            else:
                ctx_bbox = ctx_frame.get("gt_bbox") or ctx_frame.get("pred_bbox")
                if ctx_bbox is None:
                    success = False
                    break

            frame_source = load_frame(ctx_frame_idx, frames_root, sequence_id, video_path)
            if frame_source is None:
                success = False
                break

            out_name = f"{sample_id}_ctx{ci}.jpg"
            out_path = os.path.join(output_images_dir, out_name)
            if not save_overlay_image(frame_source, ctx_bbox, GREEN, out_path, resize):
                success = False
                break

            image_paths.append(out_name)

        if not success:
            continue

        # Query frame (red bbox showing SAM3's prediction — same as target since correct)
        frame_source = load_frame(frame_idx, frames_root, sequence_id, video_path)
        if frame_source is None:
            continue

        out_name = f"{sample_id}_query.jpg"
        out_path = os.path.join(output_images_dir, out_name)
        if not save_overlay_image(frame_source, pred_bbox, RED, out_path, resize):
            continue

        image_paths.append(out_name)

        num_images = len(image_paths)
        image_tokens = "<image>" * num_images
        
        prompt = PROMPT_TEMPLATE.format(
            image_tokens=image_tokens,
            num_context=num_images - 1,
            total=num_images,
        )
        
        # Build GT answer
        if gt_bbox is None:
            gt = json.dumps({"visible": False, "box_2d": [0, 0, 0, 0]})
        else:
            answer_gt_bbox = resize_bbox(gt_bbox, frame_orig_size, resized_size) if resize else gt_bbox
            gt = json.dumps({"visible": True, "box_2d": answer_gt_bbox})
        
        # Store IoU for visualization/debugging
        mask_iou = cf.get("iou", 0.0)
        bbox_iou = compute_bbox_iou(pred_bbox, gt_bbox) if pred_bbox and gt_bbox else 0.0

        is_reapp_sample = reappearance_only and occ_id is not None
        samples.append({
            "prompt": prompt,
            "images": image_paths,
            "answer": gt,
            "data_type": "image",
            "problem_type": "tracking_verification",
            "problem_reserved_text": prompt,
            "problem_id": f"{sequence_id}_obj{obj_id}",
            "_mask_iou": mask_iou,  # Metadata for viz
            "_bbox_iou": bbox_iou,   # Metadata for viz
            "_is_reappearance": is_reapp_sample,
            "is_sam3_correct": True,
        })

    # ---- CORRECT "both none" samples: no GT + no prediction ----
    # These are frames where the object is not visible AND SAM3 correctly didn't
    # predict anything. The model should learn to output visible=false here.
    # Without these, the model never sees visible=false in a "correct" context.
    both_none_frames = [
        f for f in obj_frames
        if not f.get("has_gt", False)
        and f.get("pred_bbox") is None
        and not f.get("has_prediction", True)  # SAM3 didn't predict
    ]
    # Limit: at most ~20% of correct samples should be both_none to avoid imbalance
    max_both_none = max(1, num_correct // 5)
    random.shuffle(both_none_frames)

    for bnf in both_none_frames[:max_both_none]:
        frame_idx = bnf["frame_idx"]

        # Check if this frame falls within a known occlusion period
        # so we can use reappearance-style context (pre-occlusion + during-occlusion)
        matching_occ_id = None
        occlusions = obj_data.get("occlusions", [])
        for occ in occlusions:
            occ_start = occ.get("start_frame", 0)
            occ_end = occ.get("end_frame", float("inf"))
            if occ_start <= frame_idx < occ_end:
                matching_occ_id = occ.get("occlusion_id")
                break

        if matching_occ_id is not None:
            # During a known occlusion → use reappearance-style context
            # (pre-occlusion frames + 1 during-occlusion frame)
            context = find_reappearance_context_frames(
                obj_frames=obj_frames,
                obj_data=obj_data,
                failure_frame_idx=frame_idx,
                occlusion_id=matching_occ_id,
                num_before_occlusion=num_context_frames - 1,
                num_during_occlusion=1,
                min_iou=correct_iou_threshold,
            )
        else:
            # Not in a known occlusion → use standard context
            context = find_correct_context_frames(
                obj_frames, frame_idx, num_context_frames, min_iou=correct_iou_threshold,
            )

        # Remove any context frame at the same frame_idx as the query
        context = [c for c in context if c["frame_idx"] != frame_idx]

        if len(context) < max(1, num_context_frames // 2):
            continue

        sample_id = f"{sequence_id}_obj{obj_id}_f{frame_idx}_correct_notvisible"
        image_paths = []
        success = True

        # Context frames (green bbox from when object was visible, or no bbox during occlusion)
        for ci, ctx_frame in enumerate(context):
            ctx_frame_idx = ctx_frame["frame_idx"]
            is_occlusion_frame = ctx_frame.get("_during_occlusion", False)

            if is_occlusion_frame:
                ctx_bbox = None  # No bbox — object is hidden
            else:
                ctx_bbox = ctx_frame.get("gt_bbox") or ctx_frame.get("pred_bbox")
                if ctx_bbox is None:
                    success = False
                    break

            frame_source = load_frame(ctx_frame_idx, frames_root, sequence_id, video_path)
            if frame_source is None:
                success = False
                break

            out_name = f"{sample_id}_ctx{ci}.jpg"
            out_path = os.path.join(output_images_dir, out_name)
            if not save_overlay_image(frame_source, ctx_bbox, GREEN, out_path, resize):
                success = False
                break

            image_paths.append(out_name)

        if not success:
            continue

        # Query frame (no red bbox — SAM3 didn't predict, which is correct)
        frame_source = load_frame(frame_idx, frames_root, sequence_id, video_path)
        if frame_source is None:
            continue

        out_name = f"{sample_id}_query.jpg"
        out_path = os.path.join(output_images_dir, out_name)
        if not save_overlay_image(frame_source, None, RED, out_path, resize):
            continue

        image_paths.append(out_name)

        num_images = len(image_paths)
        image_tokens = "<image>" * num_images

        prompt = PROMPT_TEMPLATE.format(
            image_tokens=image_tokens,
            num_context=num_images - 1,
            total=num_images,
        )

        gt = json.dumps({"visible": False, "box_2d": [0, 0, 0, 0]})

        samples.append({
            "prompt": prompt,
            "images": image_paths,
            "answer": gt,
            "data_type": "image",
            "problem_type": "tracking_verification",
            "problem_reserved_text": prompt,
            "problem_id": f"{sequence_id}_obj{obj_id}",
            "_mask_iou": 0.0,
            "_bbox_iou": 0.0,
            "_both_none": True,
            "is_sam3_correct": True,
        })

    return samples


# ===================== Main =====================

def _save_viz_grid(sample: Dict, images_dir: Path, viz_dir: Path, viz_idx: int, viz_meta_data: Dict = None) -> None:
    """Save a visualization grid for one training sample.
    
    Shows all context frames + query frame side by side with labels.
    Draws the GT bbox (magenta) on the query frame so you can see
    the difference between SAM3's pred (red, already baked in) and GT.
    
    NOTE: This function uses cv2.imread/imwrite so all images are BGR.
    All colors passed to cv2.rectangle/putText must be BGR tuples.
    """
    # BGR color constants for this function
    BGR_MAGENTA = (255, 0, 255)  # GT bbox on query frame
    BGR_GREEN = (0, 255, 0)      # Context label text
    BGR_RED = (0, 0, 255)        # Query label text

    image_names = sample["images"]
    gt = json.loads(sample["answer"])
    is_correct = sample.get("is_sam3_correct", False)

    # Load all images (cv2.imread returns BGR)
    frames = []
    for img_name in image_names:
        img_path = images_dir / img_name
        if img_path.exists():
            img = cv2.imread(str(img_path))
            if img is not None:
                frames.append(img)

    if not frames:
        return

    # Draw GT bbox on the query frame in magenta (distinct from red pred)
    gt_bbox = gt["box_2d"]
    query_frame = frames[-1].copy()
    x1, y1, x2, y2 = [int(v) for v in gt_bbox]
    h, w = query_frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 > x1 and y2 > y1:
        cv2.rectangle(query_frame, (x1, y1), (x2, y2), BGR_MAGENTA, 2)
    frames[-1] = query_frame

    # Resize all to same height
    target_h = 300
    resized = []
    for fr in frames:
        h, w = fr.shape[:2]
        scale = target_h / h
        new_w = int(w * scale)
        resized.append(cv2.resize(fr, (new_w, target_h)))

    # Add label bar under each frame
    labeled = []
    for fi, fr in enumerate(resized):
        bar_h = 30
        bar = np.zeros((bar_h, fr.shape[1], 3), dtype=np.uint8)
        if fi < len(resized) - 1:
            label = f"Context {fi+1}"
            color = BGR_GREEN
        else:
            label = "Query"
            color = BGR_RED
        cv2.putText(bar, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        labeled.append(np.vstack([fr, bar]))

    # Concatenate horizontally
    grid = np.hstack(labeled)

    # Title bar with IoU info
    title_h = 50  # Taller to fit two lines
    title_bar = np.zeros((title_h, grid.shape[1], 3), dtype=np.uint8)
    grid = np.vstack([title_bar, grid])
    
    suffix = 'correct' if is_correct else 'incorrect'
    out_path = viz_dir / f"viz_{viz_idx:04d}_{viz_meta_data['sequence_id']}_obj{viz_meta_data['object_id']}_{suffix}.jpg"
    cv2.imwrite(str(out_path), grid)


def main():
    parser = argparse.ArgumentParser(
        description="Generate tracking verification training data for EasyR1",
    )
    parser.add_argument(
        "--collected_dir",
        type=str,
        required=True,
        help="Path to the output folder from collect_training_data.py",
    )
    parser.add_argument(
        "--sub_dir",
        type=str,
        required=True,
        help="The subfolder folder in SAV dataset (e.g. sav_000, sav_001, etc.)",
    )
    parser.add_argument(
        "--sequence_id",
        type=str,
        default=None,
        help="If specified, only process this sequence ID (e.g. 'sav_0000001')"
    )
    parser.add_argument(
        "--frames_root",
        type=str,
        default=None,
        help="Root directory for video frames (e.g., JPEGImages/). "
             "Frames are expected at {frames_root}/{sequence_id}/{frame:05d}.jpg. "
             "Not required when using SA-V training format (video_path in collected data).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for overlay images and training JSON",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="tracking_verification_train.json",
        help="Output JSON filename",
    )
    parser.add_argument(
        "--num_context_frames",
        type=int,
        default=4,
        help="Number of context frames (green bbox) per sample",
    )
    parser.add_argument(
        "--max_samples_per_object",
        type=int,
        default=20,
        help="Maximum INCORRECT samples per object per sequence",
    )
    parser.add_argument(
        "--correct_ratio",
        type=float,
        default=0.4,
        help="Ratio of CORRECT samples (0.4 = 40%% CORRECT, 60%% INCORRECT)",
    )
    parser.add_argument(
        "--correct_iou_threshold",
        type=float,
        default=0.75,
        help="Minimum IoU for a frame to be used as context or labeled CORRECT. "
             "Higher than failure threshold (0.5) to ensure clean training signal. "
             "Context frames show tight GREEN bboxes, CORRECT labels are only given "
             "to genuinely well-tracked frames.",
    )
    parser.add_argument(
        "--resize",
        type=int,
        default=1000,
        help="Resize images (max dimension). None = no resize.",
    )
    parser.add_argument(
        "--save_viz",
        type=int,
        default=0,
        help="Number of visualization grids to save (0 = disabled). "
             "Saves side-by-side context+query frames with labels.",
    )
    parser.add_argument(
        "--max_sequences",
        type=int,
        default=None,
        help="Maximum number of sequences to process (for testing/debugging). "
             "If None, processes all sequences.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--reappearance_only",
        action="store_true",
        default=False,
        help="Only generate reappearance samples (both CORRECT and INCORRECT). "
             "INCORRECT: frames where SAM3 failed after object reappeared post-occlusion. "
             "CORRECT: frames where SAM3 correctly re-identified the object post-occlusion. "
             "Both use pre-occlusion context frames so the model learns the reappearance pattern.",
    )
    parser.add_argument(
        "--overwrite_existing",
        action="store_true",
        default=False,
        help="Whether to overwrite existing output JSON file. By default, the script will "
             "resume from existing file and skip already-processed sequences. Use this flag to "
             "start fresh and overwrite any existing output.",
    )
    parser.add_argument(
        "--file_saved_period",
        type=int,
        default=100,
        help="Period (in the number of accumulated samples) to save intermediate output JSON file. "
    )
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Load collected data (supports both JSON array and JSONL formats)
    logger.info(f"Loading collected data from folder: {args.collected_dir}")
    collected_dir = Path(args.collected_dir)
    sub_dir = args.sub_dir
    
    # Load all the json files. 
    # Folder structure: <collected_dir>/<sub_dir>/tracking_result/*.json
    all_sequences = []
    for current_sub_dir in collected_dir.iterdir():
        if not current_sub_dir.is_dir():
            continue
        if sub_dir is not None and current_sub_dir.name != sub_dir:
            continue
        json_dir = current_sub_dir / "tracking_result"
        if not json_dir.exists():
            logger.warning(f"No tracking_result directory in {current_sub_dir}, skipping")
            continue
        json_files = list(json_dir.glob("*.json"))
        if not json_files:
            logger.warning(f"No JSON files found in {json_dir}, skipping")
            continue

        for json_file in json_files:
            try:
                with open(json_file) as f:
                    data = json.load(f)
                    all_sequences.append(data)
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping invalid JSON file {json_file}: {e}")

    print(f"Loaded {len(all_sequences)} sequences from {collected_dir} with sub_dir={sub_dir}")
    print(f"Example sequence keys: {list(all_sequences[0].keys()) if all_sequences else 'N/A'}")
    
    # Limit sequences if requested
    if args.max_sequences and args.max_sequences < len(all_sequences):
        all_sequences = all_sequences[:args.max_sequences]
        logger.info(f"Limited to {len(all_sequences)} sequences (--max_sequences={args.max_sequences})")

    # Filter only chosen sequence_id if specified
    if args.sequence_id:
        all_sequences = [s for s in all_sequences if s.get("sequence_id") == args.sequence_id]
        logger.info(f"Filtered to sequence_id={args.sequence_id}, {len(all_sequences)} sequences remain")
    
    # Create output directories
    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup viz directory early if needed
    viz_dir = None
    viz_saved = 0
    if args.save_viz > 0:
        viz_dir = output_dir / "viz"
        viz_dir.mkdir(exist_ok=True)
    
    # Resume: Load existing samples and track which sequences have been processed
    if args.overwrite_existing:
        logger.info(f"--overwrite_existing specified, starting fresh and ignoring any existing output file.")
    output_json_path = output_dir / args.output_json
    all_samples = []
    processed_sequences = set()
    
    if output_json_path.exists():
        logger.info(f"Found existing output file: {output_json_path}")
        if not args.overwrite_existing:
            logger.info("Loading existing samples to resume processing...")
            with open(output_json_path) as f:
                existing_samples = json.load(f)
            all_samples = existing_samples
            # Extract sequence IDs from problem_id (format: "{sequence_id}_obj{obj_id}")
            for sample in existing_samples:
                problem_id = sample.get("problem_id", "")
                if problem_id:
                    # Extract sequence_id (everything before "_obj")
                    seq_id = problem_id.split("_obj")[0]
                    processed_sequences.add(seq_id)
            logger.info(f"Loaded {len(existing_samples)} existing samples from {len(processed_sequences)} sequences")
            logger.info(f"Will skip already-processed sequences: {sorted(list(processed_sequences))[:10]}{'...' if len(processed_sequences) > 10 else ''}")
        else:
            logger.info(f"--overwrite_existing is True, ignoring existing file and starting fresh.")
    else:
        logger.info("No existing output file found. Starting fresh.")
    
    # Track initial count for logging
    initial_sample_count = len(all_samples)
    
    # Generate samples
    stats = {
        "total_sequences": 0,
        "total_correct": 0,
        "total_correct_reappearance": 0,
        "total_correct_both_none": 0,
        "total_incorrect": 0,
        "total_incorrect_reappearance": 0,
        "total_incorrect_not_present": 0,
        "total_false_positive": 0,
        "total_low_iou": 0,
        "skipped_sequences": 0,
    }
    
    for seq_data in all_sequences:
        seq_id = seq_data.get("sequence_id", "")
        objects = seq_data.get("objects", {})
        video_path = seq_data.get("video_path")  # MP4 path (SA-V train format)

        # Skip if already processed (resume functionality)
        if seq_id in processed_sequences:
            logger.info(f"Skipping already-processed sequence: {seq_id}")
            stats["skipped_sequences"] += 1
            continue

        logger.info(f"Processing sequence: {seq_id}")

        if not objects:
            stats["skipped_sequences"] += 1
            continue

        # Verify we have a frame source
        if not video_path and not args.frames_root:
            logger.warning(f"No video_path in data and no --frames_root specified, skipping {seq_id}")
            stats["skipped_sequences"] += 1
            continue

        stats["total_sequences"] += 1

        for obj_id_str, obj_data in objects.items():
            obj_id = int(obj_id_str)

            samples = generate_samples_for_object(
                sequence_id=seq_id,
                obj_id=obj_id,
                obj_data=obj_data,
                frames_root=args.frames_root,
                video_path=video_path,
                output_images_dir=str(images_dir),
                num_context_frames=args.num_context_frames,
                max_incorrect_samples=args.max_samples_per_object,
                correct_ratio=args.correct_ratio,
                correct_iou_threshold=args.correct_iou_threshold,
                resize=args.resize,
                reappearance_only=args.reappearance_only,
            )

            for s in samples:
                is_reapp = s.get("_is_reappearance", False)
                is_not_present = s.get("_object_not_present", False)
                is_both_none = s.get("_both_none", False)
                is_correct = s.get("is_sam3_correct", False)
                if is_correct:
                    stats["total_correct"] += 1
                    if is_reapp:
                        stats["total_correct_reappearance"] += 1
                    if is_both_none:
                        stats["total_correct_both_none"] += 1
                else:
                    stats["total_incorrect"] += 1
                    if is_reapp:
                        stats["total_incorrect_reappearance"] += 1
                    if is_not_present:
                        stats["total_incorrect_not_present"] += 1
                    failure_type = s.get("failure_type", None)
                    if failure_type:
                        key = f"total_{failure_type}"
                        stats[key] = stats.get(key, 0) + 1

            # Save viz grids immediately as samples come in
            if viz_dir is not None and viz_saved < args.save_viz:
                for sample in samples:
                    if viz_saved >= args.save_viz:
                        break
                    viz_meta_data = {"sequence_id": seq_id, "object_id": obj_id}
                    _save_viz_grid(sample, images_dir, viz_dir, viz_saved, viz_meta_data)
                    viz_saved += 1

            all_samples.extend(samples)

            if len(all_samples) % args.file_saved_period == 0 and len(all_samples) > 0:
                # Save intermediate JSON file periodically
                with open(output_json_path, "w") as f:
                    json.dump(all_samples, f, indent=2)
                logger.info(f"Saved intermediate output after processing {len(all_samples)} samples so far...")

        # Clear video frame cache after processing each sequence to save memory
        if video_path:
            _video_loader.clear_cache(video_path)
    
    if viz_dir is not None:
        logger.info(f"Saved {viz_saved} visualizations to {viz_dir}")
    
    # Shuffle
    random.shuffle(all_samples)
    
    # Save training JSON (overwrite with combined existing + new samples)
    with open(output_json_path, "w") as f:
        json.dump(all_samples, f, indent=2)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Data generation complete!")
    if initial_sample_count > 0:
        logger.info(f"  Existing samples: {initial_sample_count}")
        logger.info(f"  New samples added: {len(all_samples) - initial_sample_count}")
    logger.info(f"  Sequences processed (this run): {stats['total_sequences']}")
    logger.info(f"  Sequences skipped: {stats['skipped_sequences']}")
    logger.info(f"  Total samples (cumulative): {len(all_samples)}")
    logger.info(f"  CORRECT samples: {stats['total_correct']}")
    if stats['total_correct_reappearance'] > 0:
        logger.info(f"    - Reappearance correct: {stats['total_correct_reappearance']} ({stats['total_correct_reappearance']/max(1,stats['total_correct'])*100:.1f}% of correct)")
    if stats['total_correct_both_none'] > 0:
        logger.info(f"    - Both none (no pred + no GT): {stats['total_correct_both_none']} ({stats['total_correct_both_none']/max(1,stats['total_correct'])*100:.1f}% of correct)")
    logger.info(f"  INCORRECT samples: {stats['total_incorrect']}")
    if stats['total_incorrect'] > 0:
        logger.info(f"    - Reappearance failures: {stats['total_incorrect_reappearance']} ({stats['total_incorrect_reappearance']/max(1,stats['total_incorrect'])*100:.1f}% of incorrect)")
        logger.info(f"    - Object not present (false positive): {stats['total_incorrect_not_present']} ({stats['total_incorrect_not_present']/max(1,stats['total_incorrect'])*100:.1f}% of incorrect)")
    logger.info(f"  Correct ratio: {stats['total_correct'] / max(1, len(all_samples)):.2%}")
    logger.info(f"  False positives (SAM3 predicted while no gt): {stats['total_false_positive']}")
    logger.info(f"  Low IoU failures: {stats['total_low_iou']}")
    logger.info(f"  Output JSON: {output_json_path}")
    logger.info(f"  Output images: {images_dir}")
    logger.info(f"{'='*60}")

    # Cleanup video loader
    _video_loader.close()


if __name__ == "__main__":
    main()