# -*- coding: utf-8 -*-
"""
Reward function for video tracking verification task.

This task asks the VLM to:
1. Assess whether SAM3's tracking prediction is CORRECT or INCORRECT
2. If INCORRECT, provide a correction bounding box for the target object

Expected model output format:
    <think>...</think>
    <answer>{"assessment": "CORRECT"}</answer>
  or:
    <think>...</think>
    <answer>{"assessment": "INCORRECT", "boxes": [x1, y1, x2, y2]}</answer>

Ground truth format (in the "answer" / "ground_truth" field):
    {"assessment": "CORRECT"} or {"assessment": "INCORRECT", "boxes": [x1, y1, x2, y2]}

Reward components (decoupled design — no bias toward CORRECT or INCORRECT):
    - format:     Does the response follow <think>...<answer>...</answer> structure?
    - structure:  Is the <answer> content valid JSON with the right keys?
    - assessment: Did the model get CORRECT/INCORRECT right? (symmetric — same reward either way)
    - bbox:       For INCORRECT cases, how good is the correction bounding box? (IoU)

    overall = assessment_weight * assessment
            + bbox_weight * bbox
            + format_weight * format
            + structure

Visualization:
    When viz_dir is provided (via reward_function_kwargs), the reward function
    periodically saves annotated images showing model predictions vs ground truth.
    On the query frame (last image): GT bbox in green, model prediction bbox in blue.
    SAM3's prediction (red box) is already drawn on the query image.
"""

import json
import os
import re
import random
import threading
from typing import Any, Dict, List, Optional

# Module-level constants expected by EasyR1's AutoRewardManager
REWARD_NAME = "tracking_verification"
REWARD_TYPE = "batch"

# Track global step for visualization naming
_viz_counter = 0
_viz_lock = threading.Lock()

# ---------------------
# Patterns
# ---------------------
THINK_ANSWER_PATTERN = re.compile(
    r"\A\s*<think>.*?</think>\s*<answer>.*?</answer>\s*\Z",
    re.DOTALL,
)

ANSWER_CAPTURE_PATTERN = re.compile(
    r"<answer>\s*(.*?)\s*</answer>",
    re.DOTALL,
)


# ---------------------
# Utilities
# ---------------------
def extract_answer(text: str) -> Optional[str]:
    """Extract content from <answer>...</answer> tags."""
    if not isinstance(text, str):
        return None
    m = ANSWER_CAPTURE_PATTERN.search(text)
    return m.group(1).strip() if m else None


def _is_list_of_numbers(x, n=None):
    if not isinstance(x, list):
        return False
    if n is not None and len(x) != n:
        return False
    try:
        for v in x:
            float(v)
        return True
    except Exception:
        return False


def _json(s: str):
    try:
        return json.loads(s)
    except Exception:
        return None


def iou_2d(box1: List[float], box2: List[float]) -> float:
    """Compute 2D bounding box IoU."""
    if not _is_list_of_numbers(box1, 4) or not _is_list_of_numbers(box2, 4):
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


# ---------------------
# Individual reward components
# ---------------------
def tag_format_reward(response: str) -> float:
    """1.0 if response matches <think>...</think><answer>...</answer>, else 0.0."""
    return 1.0 if THINK_ANSWER_PATTERN.fullmatch(response or "") else 0.0


def structure_reward(answer_text: str) -> float:
    """
    0.5 if the *answer* content is well-formed JSON with correct keys.
    Checks: {"assessment": "CORRECT"} or {"assessment": "INCORRECT", "boxes": [4 nums]}
    """
    obj = _json(answer_text)
    if not isinstance(obj, dict):
        return 0.0
    assessment = obj.get("assessment")
    if assessment not in ("CORRECT", "INCORRECT"):
        return 0.0
    if assessment == "CORRECT":
        return 0.5
    # INCORRECT – must have boxes
    boxes = obj.get("boxes")
    if _is_list_of_numbers(boxes, 4):
        return 0.5
    return 0.0


def assessment_reward(response: str, ground_truth: str) -> float:
    """
    Symmetric assessment reward ∈ {0.0, 1.0}:
      - 1.0 if predicted assessment matches GT assessment
      - 0.0 otherwise (wrong assessment or unparseable)

    This is intentionally symmetric: the model gets the SAME reward for
    correctly predicting CORRECT as for correctly predicting INCORRECT.
    No bias toward either class.
    """
    ans = extract_answer(response) or ""
    pred = _json(ans)
    gt = _json(ground_truth)
    if not isinstance(pred, dict) or not isinstance(gt, dict):
        return 0.0

    pred_assessment = pred.get("assessment")
    gt_assessment = gt.get("assessment")
    if pred_assessment not in ("CORRECT", "INCORRECT"):
        return 0.0
    if gt_assessment not in ("CORRECT", "INCORRECT"):
        return 0.0

    return 1.0 if pred_assessment == gt_assessment else 0.0


def bbox_reward(response: str, ground_truth: str) -> float:
    """
    Bounding box reward ∈ [0.0, 1.0]:
      - Only non-zero when BOTH pred and GT say INCORRECT
      - Returns IoU(pred_box, gt_box)
      - 0.0 for CORRECT cases or wrong assessment (no bbox to evaluate)
    """
    ans = extract_answer(response) or ""
    pred = _json(ans)
    gt = _json(ground_truth)
    if not isinstance(pred, dict) or not isinstance(gt, dict):
        return 0.0

    pred_assessment = pred.get("assessment")
    gt_assessment = gt.get("assessment")

    # Only evaluate bbox when both agree it's INCORRECT
    if pred_assessment != "INCORRECT" or gt_assessment != "INCORRECT":
        return 0.0

    pred_boxes = pred.get("boxes")
    gt_boxes = gt.get("boxes")
    if pred_boxes is not None and gt_boxes is not None:
        return iou_2d(pred_boxes, gt_boxes)

    return 0.0


# ---------------------
# Visualization
# ---------------------
def _save_viz(
    item: Dict[str, Any],
    result: Dict[str, float],
    response: str,
    gt_extracted: str,
    viz_dir: str,
    batch_idx: int,
) -> None:
    """Save an annotated visualization image for one sample.

    On the query frame (last image), draws:
      - GT bbox in GREEN (dashed) — ground truth location
      - Model prediction bbox in BLUE — model's correction
      - SAM3's prediction (red box) is already in the image

    Also saves a text summary alongside the image.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return

    # Get image paths (stored by dataset as JSON string)
    image_paths_str = item.get("image_paths", "")
    if not image_paths_str:
        return
    try:
        image_paths = json.loads(str(image_paths_str))
    except Exception:
        return
    if not image_paths:
        return

    # Load the query frame (last image)
    query_path = image_paths[-1]
    if not os.path.exists(query_path):
        return

    try:
        img = Image.open(query_path).convert("RGB")
    except Exception:
        return

    draw = ImageDraw.Draw(img)
    gt = _json(gt_extracted)
    ans_text = extract_answer(response) or ""
    pred = _json(ans_text)

    problem_id = str(item.get("problem_id", f"sample_{batch_idx}"))

    # Draw GT bbox in GREEN (if INCORRECT with GT box)
    if isinstance(gt, dict) and gt.get("assessment") == "INCORRECT":
        gt_boxes = gt.get("boxes")
        if _is_list_of_numbers(gt_boxes, 4):
            x1, y1, x2, y2 = [int(v) for v in gt_boxes]
            # Draw dashed-style green box (use thicker lines)
            for offset in range(3):
                draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline="lime")
            draw.text((x1, max(0, y1 - 15)), "GT", fill="lime")

    # Draw model prediction bbox in BLUE (if model says INCORRECT)
    if isinstance(pred, dict) and pred.get("assessment") == "INCORRECT":
        pred_boxes = pred.get("boxes")
        if _is_list_of_numbers(pred_boxes, 4):
            x1, y1, x2, y2 = [int(v) for v in pred_boxes]
            for offset in range(3):
                draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline="dodgerblue")
            draw.text((x1, max(0, y1 - 15)), "PRED", fill="dodgerblue")

    # Add text overlay with summary
    gt_assessment = gt.get("assessment", "?") if isinstance(gt, dict) else "?"
    pred_assessment = pred.get("assessment", "?") if isinstance(pred, dict) else "PARSE_FAIL"
    score = result.get("overall", 0.0)

    # Write summary at top of image
    summary = f"GT:{gt_assessment} | Pred:{pred_assessment} | Score:{score:.2f}"
    draw.rectangle([0, 0, len(summary) * 8, 18], fill="black")
    draw.text((2, 2), summary, fill="white")

    # Save image
    safe_id = problem_id.replace("/", "_")
    global _viz_counter
    with _viz_lock:
        call_num = _viz_counter
    img_filename = f"{call_num:06d}_{safe_id}_b{batch_idx}.jpg"
    img_path = os.path.join(viz_dir, img_filename)
    img.save(img_path, quality=90)

    # Save text summary
    txt_path = img_path.replace(".jpg", ".txt")
    with open(txt_path, "w") as f:
        f.write(f"problem_id: {problem_id}\n")
        f.write(f"gt_assessment: {gt_assessment}\n")
        f.write(f"pred_assessment: {pred_assessment}\n")
        f.write(f"scores: {json.dumps(result)}\n")
        if isinstance(gt, dict) and gt.get("boxes"):
            f.write(f"gt_bbox: {gt['boxes']}\n")
        if isinstance(pred, dict) and pred.get("boxes"):
            f.write(f"pred_bbox: {pred['boxes']}\n")
            if isinstance(gt, dict) and gt.get("boxes"):
                f.write(f"bbox_iou: {iou_2d(pred['boxes'], gt['boxes']):.4f}\n")
        f.write(f"\nmodel_output:\n{item.get('response', '')}\n")


# ---------------------
# Public API (batch interface)
# ---------------------
def compute_score(
    reward_inputs: List[Dict[str, Any]],
    assessment_weight: float = 0.6,
    bbox_weight: float = 0.3,
    format_weight: float = 0.1,
    viz_dir: Optional[str] = None,
    viz_every_n_calls: int = 10,
    viz_max_samples: int = 8,
) -> List[Dict[str, float]]:
    """
    Batch reward interface compatible with EasyR1's BatchFunctionRewardManager.

    Each item in reward_inputs:
        {
            "response": str,        # Model's full output
            "response_length": int,
            "ground_truth": str,    # JSON string: {"assessment": "CORRECT"} or {"assessment": "INCORRECT", "boxes": [...]}
            # Optional extra fields passed from non_tensor_batch:
            "problem_id": str,      # Sequence identifier
            "image_paths": str,     # JSON-encoded list of image paths
        }

    Returns: list of dict with keys {overall, format, assessment, bbox, structure_reward}

    Visualization:
        If viz_dir is set, saves annotated query-frame images every viz_every_n_calls
        calls, up to viz_max_samples per call. Images show:
          - RED box: SAM3 prediction (already in image)
          - GREEN box: Ground truth bbox
          - BLUE box: Model's predicted bbox

    Reward design (decoupled):
        overall = assessment_weight * assessment
                + bbox_weight * bbox
                + format_weight * format
                + structure

    With default weights (0.6, 0.3, 0.1):
        - Correct CORRECT:                       0.6*1 + 0.3*0 + 0.1*1 + 0.5 = 1.2
        - Correct INCORRECT, perfect bbox:       0.6*1 + 0.3*1 + 0.1*1 + 0.5 = 1.5
        - Correct INCORRECT, IoU=0.5:            0.6*1 + 0.3*0.5 + 0.1*1 + 0.5 = 1.35
        - Correct INCORRECT, IoU=0.0:            0.6*1 + 0.3*0 + 0.1*1 + 0.5 = 1.2
        - Wrong assessment:                      0.6*0 + 0.3*0 + 0.1*1 + 0.5 = 0.6

    Key property: Assessment reward is SYMMETRIC (1.0 for either correct
    CORRECT or correct INCORRECT). No bias toward always predicting one class.
    """
    if not isinstance(reward_inputs, list):
        raise ValueError("Please use `reward_type=batch` for this reward function.")

    global _viz_counter

    results: List[Dict[str, float]] = []
    responses: List[str] = []
    gt_extracted_list: List[str] = []

    for idx, item in enumerate(reward_inputs):
        try:
            raw_response = item.get("response", "") or ""
            # Normalize tag whitespace (helps strict parsing)
            response = re.sub(r"\s*(<|>|/)\s*", r"\1", raw_response)

            gt_raw = item.get("ground_truth", "") or ""
            # ground_truth may be wrapped in <answer>...</answer>; extract if so
            gt_extracted = extract_answer(gt_raw) or gt_raw

            responses.append(response)
            gt_extracted_list.append(gt_extracted)

            # 1) Format reward
            f_score = tag_format_reward(response)

            # 2) Structure reward (only if format is OK, else 0)
            ans = extract_answer(response) or ""
            s_reward = structure_reward(ans) if f_score > 0 else 0.0

            # 3) Assessment reward (symmetric: same for CORRECT and INCORRECT)
            a_score = assessment_reward(response, gt_extracted)

            # 4) Bbox reward (only for correct INCORRECT predictions)
            b_score = bbox_reward(response, gt_extracted)

            overall = (
                assessment_weight * a_score
                + bbox_weight * b_score
                + format_weight * f_score
                + s_reward
            )

            results.append({
                "overall": float(overall),
                "format": float(f_score),
                "assessment": float(a_score),
                "bbox": float(b_score),
                "structure_reward": float(s_reward),
            })
        except Exception:
            responses.append("")
            gt_extracted_list.append("")
            results.append({
                "overall": 0.0,
                "format": 0.0,
                "assessment": 0.0,
                "bbox": 0.0,
                "structure_reward": 0.0,
            })

    # Periodic logging (1% of batches)
    if random.random() < 0.01:
        for idx, item in enumerate(reward_inputs):
            gt_raw = item.get("ground_truth", "") or ""
            gt_display = extract_answer(gt_raw) or gt_raw  # fallback to raw (no <answer> tags)
            print("type", item.get("problem_type", ""))
            print("gt", gt_display)
            print("ans", extract_answer(item.get("response", "")))
            print({
                "overall": results[idx]["overall"],
                "format": results[idx]["format"],
                "assessment": results[idx]["assessment"],
                "bbox": results[idx]["bbox"],
                "structure_reward": results[idx]["structure_reward"],
            })

    # Visualization: save annotated images periodically
    if viz_dir:
        with _viz_lock:
            _viz_counter += 1
            current_call = _viz_counter

        if current_call % viz_every_n_calls == 0:
            os.makedirs(viz_dir, exist_ok=True)
            # Select a subset of samples to visualize
            indices = list(range(len(reward_inputs)))
            random.shuffle(indices)
            indices = indices[:viz_max_samples]

            for idx in indices:
                try:
                    _save_viz(
                        item=reward_inputs[idx],
                        result=results[idx],
                        response=responses[idx],
                        gt_extracted=gt_extracted_list[idx],
                        viz_dir=viz_dir,
                        batch_idx=idx,
                    )
                except Exception as e:
                    print(f"[viz] Failed to save viz for sample {idx}: {e}")

    return results
