#!/usr/bin/env python3
"""
Build an LMDB database from sav_train videos and masks.

Stores all video frames and masks in a single LMDB file for fast training access.
Each sequence is stored with:
- Key: sequence_id (e.g., "sav_000001")
- Value: Serialized dict containing:
    - frames: List[np.ndarray] - all video frames (RGB, uint8)
    - masks: Dict[int, Dict[int, np.ndarray]] - {frame_idx: {obj_id: mask}}
    - metadata: Dict with video info (height, width, num_frames, etc.)

Usage:
    python build_sav_train_lmdb.py \
        --dataset_root /path/to/sav_train \
        --output_lmdb /path/to/sav_train.lmdb \
        [--max_sequences N] \
        [--sequence_id ID]
"""

import argparse
import json
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import cv2
import io
import lmdb
import numpy as np
from PIL import Image as PILImage

try:
    import pycocotools.mask as mask_utils
    HAS_PYCOCOTOOLS = True
except ImportError:
    HAS_PYCOCOTOOLS = False
    logger_temp = logging.getLogger(__name__)
    logger_temp.warning("pycocotools not found, RLE mask decoding will not work")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ===================== RLE Mask Decoding =====================

def decode_rle_mask(rle_dict: Dict) -> Optional[np.ndarray]:
    """Decode RLE mask from SA-V training format.
    
    Args:
        rle_dict: Dictionary with 'size' [H, W] and 'counts' (RLE string)
    
    Returns:
        Binary mask as numpy array (H, W) or None if failed
    """
    if not HAS_PYCOCOTOOLS:
        logger.error("pycocotools required for RLE decoding")
        return None
    
    if rle_dict is None or not rle_dict:
        return None
    
    try:
        size = rle_dict.get('size', [])
        counts = rle_dict.get('counts', '')
        
        if not size or not counts:
            return None
        
        # pycocotools expects {'size': [H, W], 'counts': bytes or string}
        rle = {'size': [int(size[0]), int(size[1])], 'counts': counts}
        
        # If counts is a string, encode it to bytes for pycocotools
        if isinstance(counts, str):
            rle['counts'] = counts.encode('utf-8')
        
        mask = mask_utils.decode(rle)
        # Ensure mask is C-contiguous for proper indexing with frame arrays
        if not mask.flags['C_CONTIGUOUS']:
            mask = np.ascontiguousarray(mask)
        return mask.astype(np.uint8)
    except Exception as e:
        logger.warning(f"Failed to decode RLE mask: {e}")
        return None


def load_sav_train_annotations(json_path: str) -> Dict:
    """Load SA-V training annotations from JSON file.
    
    Args:
        json_path: Path to annotation JSON (e.g., sav_000001_manual.json)
    
    Returns:
        Dictionary with:
        - 'num_objects': number of objects
        - 'first_appeared_frame': dict of {obj_id: first_frame_idx}
        - 'masks': dict of {frame_idx: {obj_id: mask}}
        - 'annotated_frames': list of frame indices with annotations
    """
    if not os.path.exists(json_path):
        logger.error(f"Annotation file not found: {json_path}")
        return {}
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    num_objects = int(data.get('masklet_num', 0))
    first_appeared = data.get('masklet_first_appeared_frame', [])
    masklets = data.get('masklet', [])
    video_height = int(data.get('video_height', 0))
    video_width = int(data.get('video_width', 0))
    
    # Build first appearance frame dict
    first_appeared_frame = {}
    for obj_idx, frame_idx in enumerate(first_appeared):
        first_appeared_frame[obj_idx + 1] = int(frame_idx)  # obj_id is 1-indexed
    
    # Build masks dict
    # masklets is a list where masklets[ann_idx] is a list of per-object masks
    # SA-V training annotations are at 6fps from 24fps video (every 4th frame)
    # So ann_idx 0 -> frame 0, ann_idx 1 -> frame 4, ann_idx 2 -> frame 8, etc.
    
    masks = {}
    annotated_frames = []
    
    video_frame_count = int(data.get('video_frame_count', 0))
    num_annotated = len(masklets)
    
    if num_annotated > 0 and video_frame_count > 0:
        # SA-V training: annotations at 6fps from 24fps = every 4 frames
        frame_interval = 4
        
        for ann_idx, frame_masks in enumerate(masklets):
            frame_idx = ann_idx * frame_interval
            if frame_idx >= video_frame_count:
                frame_idx = video_frame_count - 1
            
            annotated_frames.append(frame_idx)
            masks[frame_idx] = {}
            
            for obj_idx, rle_mask in enumerate(frame_masks):
                obj_id = obj_idx + 1  # 1-indexed
                mask = decode_rle_mask(rle_mask)
                if mask is not None:
                    masks[frame_idx][obj_id] = mask
    
    return {
        'num_objects': num_objects,
        'first_appeared_frame': first_appeared_frame,
        'masks': masks,
        'annotated_frames': sorted(annotated_frames),
        'video_height': video_height,
        'video_width': video_width,
        'video_frame_count': video_frame_count,
    }


# ===================== Video Frame Loading =====================

def compress_frame(frame: np.ndarray, quality: int = 90) -> bytes:
    """Compress a frame to JPEG bytes.
    
    Args:
        frame: RGB numpy array (uint8, shape [H, W, 3])
        quality: JPEG quality (1-100, default 90)
    
    Returns:
        Compressed JPEG bytes
    """
    pil_img = PILImage.fromarray(frame)
    buffer = io.BytesIO()
    pil_img.save(buffer, format='JPEG', quality=quality)
    return buffer.getvalue()


def load_video_frames(video_path: str, compress: bool = True, quality: int = 90) -> List[Union[np.ndarray, bytes]]:
    """Load all frames from an MP4 video file.
    
    Args:
        video_path: Path to MP4 file
        compress: If True, compress frames to JPEG bytes (default: True)
        quality: JPEG quality if compressing (default: 90)
    
    Returns:
        List of frames as RGB numpy arrays (if compress=False) or JPEG bytes (if compress=True)
    """
    if not os.path.exists(video_path):
        logger.error(f"Video file not found: {video_path}")
        return []
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Failed to open video: {video_path}")
        return []
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        if compress:
            # Compress to JPEG bytes
            compressed = compress_frame(frame_rgb, quality=quality)
            frames.append(compressed)
        else:
            frames.append(frame_rgb)
    
    cap.release()
    return frames


def process_sequence(
    sequence_id: str,
    video_path: str,
    annotation_path: str,
) -> Optional[Dict]:
    """Process a single sequence and return data for LMDB storage.
    
    Returns:
        Dictionary with 'frames', 'masks', and 'metadata' keys, or None if failed
    """
    logger.info(f"Processing sequence: {sequence_id}")
    
    # Load video frames (compressed as JPEG bytes)
    logger.info(f"  Loading video frames from {video_path}")
    frames_compressed = load_video_frames(video_path, compress=True, quality=90)
    if not frames_compressed:
        logger.error(f"  Failed to load frames for {sequence_id}")
        return None
    
    num_frames = len(frames_compressed)
    if num_frames == 0:
        logger.error(f"  No frames found for {sequence_id}")
        return None
    
    # Get video dimensions from first frame (decompress temporarily)
    first_frame_pil = PILImage.open(io.BytesIO(frames_compressed[0]))
    video_width, video_height = first_frame_pil.size
    
    # Load annotations
    logger.info(f"  Loading annotations from {annotation_path}")
    annotations = load_sav_train_annotations(annotation_path)
    if not annotations:
        logger.error(f"  Failed to load annotations for {sequence_id}")
        return None
    
    # Extract masks from annotations
    # annotations['masks'] is {frame_idx: {obj_id: mask}}
    masks_dict = annotations.get('masks', {})
    
    # Ensure masks are numpy arrays (they should be from load_sav_train_annotations)
    # Convert to uint8 binary masks if needed
    processed_masks = {}
    for frame_idx, obj_masks in masks_dict.items():
        processed_masks[int(frame_idx)] = {}
        for obj_id, mask in obj_masks.items():
            if mask is not None:
                # Ensure mask is uint8 binary
                if mask.dtype != np.uint8:
                    mask = (mask > 0.5).astype(np.uint8)
                else:
                    mask = (mask > 0).astype(np.uint8)
                processed_masks[int(frame_idx)][int(obj_id)] = mask
    
    # Build metadata
    metadata = {
        'sequence_id': sequence_id,
        'video_height': video_height,
        'video_width': video_width,
        'num_frames': num_frames,
        'num_objects': annotations.get('num_objects', 0),
        'first_appeared_frame': annotations.get('first_appeared_frame', {}),
        'annotated_frames': sorted(annotations.get('annotated_frames', [])),
        'video_frame_count': annotations.get('video_frame_count', num_frames),
    }
    
    logger.info(
        f"  Loaded {num_frames} frames, {len(processed_masks)} annotated frames, "
        f"{metadata['num_objects']} objects"
    )
    
    return {
        'frames': frames_compressed,  # Compressed JPEG bytes
        'masks': processed_masks,
        'metadata': metadata,
        'compressed': True,  # Flag to indicate frames are compressed
    }


def build_lmdb(
    dataset_root: str,
    output_lmdb: str,
    max_sequences: Optional[int] = None,
    sequence_id_filter: Optional[str] = None,
    map_size: int = 1099511627776,  # 1TB default (can be increased)
):
    """Build LMDB database from sav_train dataset.
    
    Supports two directory structures:
    1. With sav_XXX subdirectories: dataset_root/sav_000/sav_000001.mp4
    2. Flat structure: dataset_root/sav_000001.mp4 (all sequences in one directory)
    
    Args:
        dataset_root: Root directory containing sav_XXX subdirectories OR MP4 files directly
        output_lmdb: Path to output LMDB file
        max_sequences: Maximum number of sequences to process (None = all)
        sequence_id_filter: Process only this sequence ID (None = all)
        map_size: LMDB map size in bytes (default 1TB)
    """
    # Check if we have sav_XXX subdirectories or flat structure
    sav_subdirs = sorted([
        d for d in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, d)) and d.startswith('sav_')
    ])
    
    all_sequences = []
    
    if sav_subdirs:
        # Structure: dataset_root/sav_XXX/sav_XXXXXX.mp4
        logger.info(f"Found {len(sav_subdirs)} sav_XXX subdirectories")
        for sav_subdir in sav_subdirs:
            subdir_path = os.path.join(dataset_root, sav_subdir)
            mp4_files = sorted([f for f in os.listdir(subdir_path) if f.endswith('.mp4')])
            for mp4_file in mp4_files:
                video_id = mp4_file.replace('.mp4', '')
                # Check if annotation exists
                manual_json = os.path.join(subdir_path, f"{video_id}_manual.json")
                auto_json = os.path.join(subdir_path, f"{video_id}_auto.json")
                annotation_path = None
                if os.path.exists(manual_json):
                    annotation_path = manual_json
                elif os.path.exists(auto_json):
                    annotation_path = auto_json
                
                if annotation_path:
                    all_sequences.append({
                        'video_id': video_id,
                        'video_path': os.path.join(subdir_path, mp4_file),
                        'annotation_path': annotation_path,
                    })
    else:
        # Flat structure: dataset_root/sav_XXXXXX.mp4 (all sequences in one directory)
        logger.info("No sav_XXX subdirectories found, checking for flat structure")
        mp4_files = sorted([f for f in os.listdir(dataset_root) if f.endswith('.mp4')])
        logger.info(f"Found {len(mp4_files)} MP4 files in root directory")
        
        for mp4_file in mp4_files:
            video_id = mp4_file.replace('.mp4', '')
            # Check if annotation exists in same directory
            manual_json = os.path.join(dataset_root, f"{video_id}_manual.json")
            auto_json = os.path.join(dataset_root, f"{video_id}_auto.json")
            annotation_path = None
            if os.path.exists(manual_json):
                annotation_path = manual_json
            elif os.path.exists(auto_json):
                annotation_path = auto_json
            
            if annotation_path:
                all_sequences.append({
                    'video_id': video_id,
                    'video_path': os.path.join(dataset_root, mp4_file),
                    'annotation_path': annotation_path,
                })
    
    if not all_sequences:
        logger.error(
            f"No sequences found in {dataset_root}. "
            f"Expected either sav_XXX subdirectories or MP4 files directly in the directory."
        )
        return
    
    logger.info(f"Found {len(all_sequences)} sequences with annotations")
    
    # Filter sequences if needed
    if sequence_id_filter:
        all_sequences = [s for s in all_sequences if s['video_id'] == sequence_id_filter]
        if not all_sequences:
            logger.error(f"Sequence {sequence_id_filter} not found")
            return
    
    if max_sequences:
        all_sequences = all_sequences[:max_sequences]
    
    logger.info(f"Processing {len(all_sequences)} sequences")
    
    # Create output directory if needed
    output_path = Path(output_lmdb)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Check if output directory is writable
    if not os.access(output_path.parent, os.W_OK):
        logger.error(f"Output directory is not writable: {output_path.parent}")
        return
    
    # Estimate required map_size based on number of sequences
    # Rough estimate: ~100MB per sequence (frames + masks)
    estimated_size = len(all_sequences) * 100 * 1024 * 1024  # bytes
    if estimated_size > map_size:
        logger.warning(
            f"Estimated size ({estimated_size / 1024**3:.2f} GB) exceeds map_size "
            f"({map_size / 1024**3:.2f} GB). Consider increasing --map_size"
        )
    
    # Open LMDB environment
    logger.info(f"Creating LMDB at {output_lmdb}")
    logger.info(f"Map size: {map_size / 1024**3:.2f} GB")
    try:
        env = lmdb.open(
            str(output_lmdb),
            map_size=map_size,
            readonly=False,
            create=True,
        )
    except Exception as e:
        logger.error(f"Failed to create LMDB environment: {e}")
        return
    
    stats = {
        'total': len(all_sequences),
        'success': 0,
        'failed': 0,
        'total_frames': 0,
        'total_annotated_frames': 0,
    }
    
    try:
        # Process sequences one at a time with individual transactions
        # This avoids I/O errors from very large transactions
        for idx, seq_info in enumerate(all_sequences):
            video_id = seq_info['video_id']
            video_path = seq_info['video_path']
            annotation_path = seq_info['annotation_path']
            
            logger.info(f"\n[{idx+1}/{len(all_sequences)}] Processing {video_id}")
            
            # Process sequence
            sequence_data = process_sequence(video_id, video_path, annotation_path)
            
            if sequence_data is None:
                logger.error(f"  Failed to process {video_id}")
                stats['failed'] += 1
                continue
            
            # Serialize data
            try:
                serialized_data = pickle.dumps(sequence_data)
                data_size_mb = len(serialized_data) / 1024 / 1024
                logger.info(f"  Serialized data size: {data_size_mb:.2f} MB")
            except Exception as e:
                logger.error(f"  Failed to serialize data for {video_id}: {e}")
                stats['failed'] += 1
                continue
            
            # Store in LMDB with individual transaction
            try:
                with env.begin(write=True) as txn:
                    key = video_id.encode('utf-8')
                    txn.put(key, serialized_data)
                
                stats['success'] += 1
                stats['total_frames'] += sequence_data['metadata']['num_frames']
                stats['total_annotated_frames'] += len(sequence_data['masks'])
                
                logger.info(f"  Stored {video_id} ({data_size_mb:.2f} MB)")
            except lmdb.Error as e:
                logger.error(f"  LMDB I/O error storing {video_id}: {e}")
                logger.error(f"  Data size: {data_size_mb:.2f} MB")
                stats['failed'] += 1
                # Continue with next sequence
                continue
            except Exception as e:
                logger.error(f"  Unexpected error storing {video_id}: {e}")
                stats['failed'] += 1
                continue
        
        logger.info(f"\n{'='*60}")
        logger.info(f"LMDB creation complete!")
        logger.info(f"  Total sequences: {stats['total']}")
        logger.info(f"  Successfully stored: {stats['success']}")
        logger.info(f"  Failed: {stats['failed']}")
        logger.info(f"  Total frames: {stats['total_frames']}")
        logger.info(f"  Total annotated frames: {stats['total_annotated_frames']}")
        logger.info(f"  Output LMDB: {output_lmdb}")
        logger.info(f"{'='*60}")
    
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Build LMDB database from sav_train videos and masks",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        required=True,
        help="Root directory containing sav_XXX subdirectories OR MP4 files directly",
    )
    parser.add_argument(
        "--output_lmdb",
        type=str,
        required=True,
        help="Path to output LMDB file",
    )
    parser.add_argument(
        "--max_sequences",
        type=int,
        default=None,
        help="Maximum number of sequences to process (default: all)",
    )
    parser.add_argument(
        "--sequence_id",
        type=str,
        default=None,
        help="Process only this sequence ID (default: all)",
    )
    parser.add_argument(
        "--map_size",
        type=int,
        default=1099511627776,  # 1TB
        help="LMDB map size in bytes (default: 1TB)",
    )
    
    args = parser.parse_args()
    
    build_lmdb(
        dataset_root=args.dataset_root,
        output_lmdb=args.output_lmdb,
        max_sequences=args.max_sequences,
        sequence_id_filter=args.sequence_id,
        map_size=args.map_size,
    )


if __name__ == "__main__":
    main()
