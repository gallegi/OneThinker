#!/usr/bin/env python3
"""
Inference script for the tracking verification VLM.

This module provides `TrackingVerifier`: a class that wraps the RL-finetuned
OneThinker model and can be used to verify SAM3 tracking predictions.

Usage (standalone):
    python infer_tracking_verification.py \
        --model_path /path/to/finetuned_model \
        --context_frames frame1.jpg frame2.jpg frame3.jpg \
        --query_frame current.jpg \
        --context_bboxes "100,50,300,200" "110,55,310,210" "105,48,305,205" \
        --query_bbox "200,100,400,350"

Usage (as library with SAM3):
    from infer_tracking_verification import TrackingVerifier

    verifier = TrackingVerifier(model_path="path/to/model")

    result = verifier.verify(
        context_frames=[pil_img1, pil_img2, ...],   # PIL Images
        context_bboxes=[[x1,y1,x2,y2], ...],        # GT bboxes
        query_frame=pil_query,                        # Current frame
        query_bbox=[x1, y1, x2, y2],                 # SAM3's prediction bbox
    )

    print(result.assessment)     # "CORRECT" or "INCORRECT"
    print(result.correction_bbox)  # [x1,y1,x2,y2] if INCORRECT, else None
    print(result.raw_output)       # Full model output
"""

import argparse
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image as PILImage

logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    """Result of a tracking verification call."""
    assessment: str                          # "CORRECT" or "INCORRECT"
    correction_bbox: Optional[List[int]]     # [x1,y1,x2,y2] if INCORRECT
    raw_output: str                          # Full model output text
    confidence: float                        # 0-1 confidence (from parsing)


# ===================== Drawing =====================

def draw_bbox_outline(
    frame: np.ndarray,
    bbox: List[int],
    color: Tuple[int, int, int],
    thickness: int = 3,
) -> np.ndarray:
    """Draw a bounding box outline on a frame (RGB, no fill).
    
    Only draws the border so visual features inside the box are preserved.
    """
    frame_out = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = frame_out.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return frame_out
    cv2.rectangle(frame_out, (x1, y1), (x2, y2), color, thickness)
    return frame_out


# ===================== Prompt =====================

ASSESSMENT_PROMPT = (
    "You are analyzing a video object tracking task.\n\n"
    "FRAME SEQUENCE:\n"
    "- Frames 1-{num_context} (context frames): Show the TARGET OBJECT with a GREEN bounding box. "
    "These are ground truth reference frames where the object was correctly tracked.\n"
    "- Frame {total} (final frame): Shows a RED bounding box which is the current tracker's prediction.\n\n"
    "TASK:\n"
    "Compare the RED box in the final frame with the GREEN boxes in the context frames.\n"
    "- If the RED box is on the SAME object as the GREEN boxes (correct tracking) → assessment: CORRECT\n"
    "- If the RED box is on a DIFFERENT object, wrong location, or covers no object → assessment: INCORRECT, "
    "and provide the bounding box of the correct target object in the final frame.\n"
)

TYPE_SUFFIX = (
    "Assess whether the tracker's prediction (RED outline in the final frame) correctly identifies "
    "the same target object shown with GREEN outlines in the earlier frames.\n"
    "If CORRECT, output: {\"assessment\": \"CORRECT\"}\n"
    "If INCORRECT, also provide the bounding box [x1, y1, x2, y2] of the correct target object "
    "in the final frame:\n"
    "{\"assessment\": \"INCORRECT\", \"boxes\": [x1, y1, x2, y2]}\n"
    "Coordinates are in pixels relative to the image dimensions.\n"
    "within the <answer>...</answer> tags.\n"
    "Example (correct):\n<answer>{\"assessment\": \"CORRECT\"}</answer>\n"
    "Example (incorrect):\n<answer>{\"assessment\": \"INCORRECT\", \"boxes\": [120, 45, 350, 280]}</answer>"
)

QUESTION_TEMPLATE = (
    "{Question}\n"
    "Please answer this question based on the visual content."
    "Provide your thinking process between the <think> and </think> tags, "
    "and then give your final answer between the <answer> and </answer> tags."
    "At the end, you must output the final answer in the format:\n"
    "<answer><your_answer_here></answer>\n"
)


# ===================== TrackingVerifier =====================

class TrackingVerifier:
    """
    Wraps a finetuned OneThinker model for tracking verification.
    
    The model takes multi-image input:
      - N context frames with GREEN bbox overlays
      - 1 query frame with RED bbox overlay
    And outputs assessment + correction bbox.
    """
    
    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        resize_size: int = 840,
        max_new_tokens: int = 2048,
    ):
        """
        Load the finetuned model.
        
        Args:
            model_path: Path to finetuned checkpoint or HF model name
            device: Device to use (auto-detected if None)
            resize_size: Resize images to this max dimension
            max_new_tokens: Max tokens for generation
        """
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        
        self.resize_size = resize_size
        self.max_new_tokens = max_new_tokens
        
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        
        logger.info(f"Loading tracking verification model from {model_path}")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device if device != "cpu" else None,
        )
        self.processor = AutoProcessor.from_pretrained(model_path)
        
        if device == "cpu":
            self.model = self.model.float()
        
        self.model.eval()
        logger.info("Model loaded successfully")
    
    def _prepare_overlay_images(
        self,
        context_frames: List[PILImage.Image],
        context_bboxes: List[List[int]],
        query_frame: PILImage.Image,
        query_bbox: List[int],
    ) -> List[PILImage.Image]:
        """Prepare frames with bbox overlays."""
        GREEN = (0, 255, 0)
        RED = (255, 0, 0)
        
        images = []
        
        # Context frames with green overlays
        for frame, bbox in zip(context_frames, context_bboxes):
            frame_np = np.array(frame)
            overlay = draw_bbox_outline(frame_np, bbox, GREEN)
            images.append(PILImage.fromarray(overlay))
        
        # Query frame with red overlay
        query_np = np.array(query_frame)
        query_overlay = draw_bbox_outline(query_np, query_bbox, RED)
        images.append(PILImage.fromarray(query_overlay))
        
        # Resize all images
        resized = []
        for img in images:
            w, h = img.size
            scale = self.resize_size / max(w, h)
            if scale < 1.0:
                new_w, new_h = int(w * scale), int(h * scale)
                img = img.resize((new_w, new_h), PILImage.BILINEAR)
            resized.append(img)
        
        return resized
    
    def _build_messages(
        self, images: List[PILImage.Image],
    ) -> List[Dict]:
        """
        Build chat messages for the processor.
        
        IMPORTANT: Must match the training format from dataset.py's _build_messages.
        Training builds: <image><image>...<image>\nQuestion text
        Then splits on <image> to interleave {"type": "image"} with text fragments.
        We replicate this structure so the model sees identical token positions.
        """
        num_images = len(images)
        
        question = ASSESSMENT_PROMPT.format(
            num_context=num_images - 1,
            total=num_images,
        )
        full_text = QUESTION_TEMPLATE.format(Question=question) + TYPE_SUFFIX
        
        # Reconstruct the prompt string with <image> tokens, then split
        # (same as what dataset.py does during training)
        image_tokens = "<image>" * num_images
        prompt_str = image_tokens + "\n" + full_text
        
        # Split on <image> and interleave with image objects
        content_list = []
        img_idx = 0
        for i, text_part in enumerate(prompt_str.split("<image>")):
            if i != 0:
                # Insert actual image
                content_list.append({"type": "image", "image": images[img_idx]})
                img_idx += 1
            if text_part:
                content_list.append({"type": "text", "text": text_part})
        
        return [{"role": "user", "content": content_list}]
    
    def _parse_output(
        self,
        raw_output: str,
        original_w: int,
        original_h: int,
        resized_w: int,
        resized_h: int,
    ) -> VerificationResult:
        """Parse model output into VerificationResult."""
        # Extract answer
        answer_match = re.search(
            r"<answer>\s*(.*?)\s*</answer>", raw_output, re.DOTALL
        )
        
        if not answer_match:
            logger.warning("No <answer> tag found in model output")
            return VerificationResult(
                assessment="INCORRECT",
                correction_bbox=None,
                raw_output=raw_output,
                confidence=0.0,
            )
        
        answer_content = answer_match.group(1).strip()
        
        try:
            data = json.loads(answer_content)
        except json.JSONDecodeError:
            logger.warning(f"Could not parse JSON from answer: {answer_content[:200]}")
            # Fallback: check for CORRECT/INCORRECT in text
            if "CORRECT" in raw_output.upper():
                if "INCORRECT" in raw_output.upper():
                    return VerificationResult("INCORRECT", None, raw_output, 0.3)
                return VerificationResult("CORRECT", None, raw_output, 0.5)
            return VerificationResult("INCORRECT", None, raw_output, 0.1)
        
        assessment = data.get("assessment", "INCORRECT")
        if assessment not in ("CORRECT", "INCORRECT"):
            assessment = "INCORRECT"
        
        # Extract correction bbox and scale to original coordinates
        correction_bbox = None
        if assessment == "INCORRECT" and "boxes" in data:
            try:
                boxes = data["boxes"]
                if isinstance(boxes, list) and len(boxes) == 4:
                    x_scale = original_w / resized_w if resized_w > 0 else 1.0
                    y_scale = original_h / resized_h if resized_h > 0 else 1.0
                    correction_bbox = [
                        int(boxes[0] * x_scale),
                        int(boxes[1] * y_scale),
                        int(boxes[2] * x_scale),
                        int(boxes[3] * y_scale),
                    ]
            except (TypeError, ValueError) as e:
                logger.warning(f"Error parsing correction bbox: {e}")
        
        return VerificationResult(
            assessment=assessment,
            correction_bbox=correction_bbox,
            raw_output=raw_output,
            confidence=0.9,
        )
    
    def verify(
        self,
        context_frames: List[PILImage.Image],
        context_bboxes: List[List[int]],
        query_frame: PILImage.Image,
        query_bbox: List[int],
    ) -> VerificationResult:
        """
        Verify a SAM3 tracking prediction.
        
        Args:
            context_frames: List of PIL Images showing correctly-tracked frames
            context_bboxes: List of [x1,y1,x2,y2] bboxes for the target in context frames
            query_frame: Current frame to verify
            query_bbox: SAM3's predicted bbox in the current frame
            
        Returns:
            VerificationResult with assessment and optional correction bbox
        """
        # Get original query frame size (for coordinate rescaling)
        original_w, original_h = query_frame.size
        
        # Prepare overlay images
        images = self._prepare_overlay_images(
            context_frames, context_bboxes, query_frame, query_bbox
        )
        
        # Get resized query frame size
        resized_w, resized_h = images[-1].size
        
        # Build messages
        messages = self._build_messages(images)
        
        try:
            from qwen_vl_utils import process_vision_info
            
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info([messages])
            
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self.device)
            
            with torch.inference_mode():
                generated_ids = self.model.generate(
                    **inputs,
                    use_cache=True,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )
            
            generated_ids_trimmed = generated_ids[0][len(inputs.input_ids[0]):]
            raw_output = self.processor.decode(
                generated_ids_trimmed,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            
            logger.info(f"Model output: {raw_output[:500]}")
            
            return self._parse_output(
                raw_output, original_w, original_h, resized_w, resized_h
            )
            
        except Exception as e:
            logger.error(f"Verification inference failed: {e}")
            import traceback
            traceback.print_exc()
            return VerificationResult(
                assessment="INCORRECT",
                correction_bbox=None,
                raw_output=f"Error: {str(e)}",
                confidence=0.0,
            )
    
    def verify_from_paths(
        self,
        context_frame_paths: List[str],
        context_bboxes: List[List[int]],
        query_frame_path: str,
        query_bbox: List[int],
    ) -> VerificationResult:
        """Convenience method: verify from file paths instead of PIL Images."""
        context_frames = [PILImage.open(p).convert("RGB") for p in context_frame_paths]
        query_frame = PILImage.open(query_frame_path).convert("RGB")
        return self.verify(context_frames, context_bboxes, query_frame, query_bbox)


# ===================== CLI =====================

def main():
    parser = argparse.ArgumentParser(description="Tracking verification inference")
    parser.add_argument("--model_path", required=True, help="Path to finetuned model")
    parser.add_argument(
        "--context_frames", nargs="+", required=True,
        help="Paths to context frame images",
    )
    parser.add_argument("--query_frame", required=True, help="Path to query frame")
    parser.add_argument(
        "--context_bboxes", nargs="+", required=True,
        help='Bboxes for context frames, each as "x1,y1,x2,y2"',
    )
    parser.add_argument(
        "--query_bbox", required=True,
        help='Bbox for query frame as "x1,y1,x2,y2"',
    )
    parser.add_argument("--resize", type=int, default=840)
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    # Parse bboxes
    context_bboxes = []
    for bb_str in args.context_bboxes:
        bbox = [int(x) for x in bb_str.split(",")]
        assert len(bbox) == 4, f"Expected 4 values for bbox, got {len(bbox)}"
        context_bboxes.append(bbox)
    
    query_bbox = [int(x) for x in args.query_bbox.split(",")]
    assert len(query_bbox) == 4
    
    assert len(args.context_frames) == len(context_bboxes), \
        f"Number of context frames ({len(args.context_frames)}) != context bboxes ({len(context_bboxes)})"
    
    # Create verifier and run
    verifier = TrackingVerifier(
        model_path=args.model_path,
        resize_size=args.resize,
    )
    
    result = verifier.verify_from_paths(
        context_frame_paths=args.context_frames,
        context_bboxes=context_bboxes,
        query_frame_path=args.query_frame,
        query_bbox=query_bbox,
    )
    
    print(f"\n{'='*50}")
    print(f"Assessment: {result.assessment}")
    if result.correction_bbox:
        print(f"Correction bbox: {result.correction_bbox}")
    print(f"Confidence: {result.confidence:.2f}")
    print(f"\nFull output:\n{result.raw_output}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
