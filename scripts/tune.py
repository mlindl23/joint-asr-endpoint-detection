import torch
import json
import os
import random
import re
from datetime import datetime
import numpy as np
import argparse
import logging
import editdistance
from itertools import product
from tqdm import tqdm
from omegaconf import OmegaConf
from pathlib import Path
import inspect
import pytorch_lightning as pl

import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))
from models import ContextAwareESPnetModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def find_best_checkpoint(base_dir="checkpoints"):
    """Select the checkpoint with the lowest loss in its filename, or the newest file if none has a loss."""
    if not os.path.exists(base_dir):
        return None

    checkpoints = []
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.endswith(".ckpt"):
                full_path = os.path.join(root, file)
                checkpoints.append(full_path)

    if not checkpoints:
        return None

    loss_pattern = re.compile(r"val_loss=([0-9]+\.[0-9]+)")
    candidates = []

    for ckpt in checkpoints:
        filename = os.path.basename(ckpt)
        match = loss_pattern.search(filename)
        if match:
            loss = float(match.group(1))
            candidates.append((loss, ckpt))

    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]

    return max(checkpoints, key=os.path.getmtime)


def create_stratified_subset(data, subset_size):
    """Sample across duration groups and fill remaining slots from unused samples."""
    if len(data) <= subset_size:
        return data

    if "duration" not in data[0]:
        return random.sample(data, subset_size)

    short = [d for d in data if d.get("duration", 0) < 5]
    medium = [d for d in data if 5 <= d.get("duration", 0) < 10]
    long = [d for d in data if d.get("duration", 0) >= 10]

    target_per_bucket = subset_size // 3

    mini_val = []
    if short:
        mini_val.extend(random.sample(short, min(len(short), target_per_bucket)))
    if medium:
        mini_val.extend(random.sample(medium, min(len(medium), target_per_bucket)))
    if long:
        mini_val.extend(random.sample(long, min(len(long), target_per_bucket)))

    remaining_needed = subset_size - len(mini_val)
    if remaining_needed > 0:
        remaining_data = [d for d in data if d not in mini_val]
        if remaining_data:
            mini_val.extend(
                random.sample(
                    remaining_data, min(len(remaining_data), remaining_needed)
                )
            )

    return mini_val


def evaluate_configuration(
    model, manifest_or_data, config, global_cfg, use_threshold_filter=True
):
    """Measure WER, nearest-boundary error, and segment-count shortfall for one endpoint threshold."""
    if isinstance(manifest_or_data, str):
        with open(manifest_or_data, "r", encoding="utf-8") as f:
            data = [json.loads(line) for line in f]
    else:
        data = manifest_or_data

    total_wer_dist = 0
    total_wer_len = 0
    total_latency = 0
    num_segments = 0
    num_early = 0
    num_late = 0

    total_gt_segments = 0
    total_missed_segments = 0

    num_filtered = 0  

    import librosa

    for i, sample in enumerate(tqdm(data, desc="Eval", leave=False, mininterval=1.0)):
        audio_path = sample["audio_filepath"]
        try:
            audio, sr = librosa.load(audio_path, sr=global_cfg.tuning.audio.sample_rate)
        except Exception as e:
            logger.error(f"Error loading {audio_path}: {e}")
            continue

        audio_tensor = torch.tensor(audio, dtype=torch.float32)
        endpoint_threshold = config.get("endpoint_threshold", 0.5)

        segments = model.decode_with_endpoint(
            audio_tensor, endpoint_threshold=endpoint_threshold
        )

        gt_boundaries = sample.get("boundaries", [])
        num_gt = len(gt_boundaries)
        num_pred = len(segments)

        total_gt_segments += num_gt
        if num_pred < num_gt:
            total_missed_segments += num_gt - num_pred

        if i < 5:
            logger.info(f"  [Segs] GT: {num_gt} | Pred: {num_pred}")

        hyp_text = [s["text"] for s in segments]

        for seg in segments:
            pred_end = seg["end_time"]
            endpoint_score = seg["endpoint_score"]

            closest_diff = float("inf")
            closest_gt = -1.0

            # Match each predicted endpoint to the nearest reference boundary.
            for _, t_end in sample.get("boundaries", []):
                diff = pred_end - t_end
                if abs(diff) < abs(closest_diff):
                    closest_diff = diff
                    closest_gt = t_end

            # Exclude final flush segments when measuring threshold-triggered endpoints.
            if use_threshold_filter:
                if endpoint_score < endpoint_threshold or endpoint_score == 0.0:
                    num_filtered += 1
                    continue  

            # Measure absolute boundary error so early and late predictions both contribute.
            latency_ms = abs(closest_diff) * 1000

            total_latency += latency_ms
            num_segments += 1

            if closest_diff < 0:
                num_early += 1
            else:
                num_late += 1

            if i < 3 and num_segments <= 10:
                logger.info(
                    f"  [Lat] Pred: {pred_end:.3f}s | GT: {closest_gt:.3f}s | "
                    f"Diff: {closest_diff*1000:.1f}ms | Score: {endpoint_score:.3f}"
                )

        full_hyp = " ".join(hyp_text)
        ref_text = sample["text"]

        dist = editdistance.eval(full_hyp.split(), ref_text.split())
        length = len(ref_text.split())

        total_wer_dist += dist
        total_wer_len += length

        # Stop evaluating configurations with high WER after the initial samples.
        if i == 19:
            current_wer = total_wer_dist / total_wer_len if total_wer_len > 0 else 1.0
            if current_wer > 0.8:
                logger.info(
                    f"Early stopping config due to high WER ({current_wer:.2f}) at 20 samples."
                )
                return 1.0, 0.0, 1.0

    wer = total_wer_dist / total_wer_len if total_wer_len > 0 else 1.0
    avg_latency = total_latency / num_segments if num_segments > 0 else 0.0
    missed_ratio = (
        total_missed_segments / total_gt_segments if total_gt_segments > 0 else 0.0
    )

    early_ratio = num_early / num_segments if num_segments > 0 else 0.0
    late_ratio = num_late / num_segments if num_segments > 0 else 0.0

    total_segments = num_segments + num_filtered
    detection_rate = num_segments / total_segments if total_segments > 0 else 0.0

    logger.info(f"\n{'='*60}")
    logger.info(
        f"Threshold: {config.get('endpoint_threshold')} (Filter: {use_threshold_filter})"
    )
    logger.info(f"{'='*60}")
    logger.info(f"WER: {wer:.4f}")
    logger.info(f"Latency: {avg_latency:.2f}ms")
    logger.info(
        f"Segments: {num_segments} (Filtered: {num_filtered}, Detection Rate: {detection_rate*100:.1f}%)"
    )
    logger.info(
        f"Early: {num_early} ({early_ratio*100:.1f}%) | Late: {num_late} ({late_ratio*100:.1f}%)"
    )
    logger.info(
        f"Missed GT Segments: {total_missed_segments}/{total_gt_segments} ({missed_ratio*100:.1f}%)"
    )
    logger.info(f"{'='*60}\n")

    return wer, avg_latency, missed_ratio


def grid_search(model_path, manifest_path, subset_size=None, use_threshold_filter=True):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    logger.info(f"Loading model from {model_path}...")
    model = ContextAwareESPnetModel.load_from_checkpoint(
        model_path,
        map_location="cuda" if torch.cuda.is_available() else "cpu",
        weights_only=False,
    )
    model.eval()
    model.freeze()

    script_dir = Path(__file__).parent
    config_path = script_dir.parent / "config.yaml"
    cfg = OmegaConf.load(config_path)

    if "seed" in cfg:
        pl.seed_everything(cfg.seed)

    param_grid = OmegaConf.to_container(cfg.tuning.param_grid, resolve=True)

    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in product(*values)]

    best_score = float("inf")
    best_config = None

    with open(manifest_path, "r", encoding="utf-8") as f:
        full_data = [json.loads(line) for line in f]

    if subset_size:
        eval_data = create_stratified_subset(full_data, subset_size)
        logger.info(
            f"Using stratified subset of size {len(eval_data)} (from {len(full_data)})"
        )
    else:
        eval_data = full_data

    filter_mode = "threshold-filtered" if use_threshold_filter else "all-segments"
    print(f"Starting Grid Search with {len(combinations)} configurations...")
    print(f"Latency calculation mode: {filter_mode}")

    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    history_path = os.path.join(output_dir, f"tuning_results_{timestamp}.json")
    latest_path = os.path.join(output_dir, "tuning_results.json")

    results = []

    for i, config in enumerate(combinations):
        logger.info(f"\nTesting config {i+1}/{len(combinations)}: {config}")

        wer, latency, missed_ratio = evaluate_configuration(
            model, eval_data, config, cfg, use_threshold_filter=use_threshold_filter
        )

        # Combine WER and boundary error after scaling by their reference values.
        norm_wer = wer / cfg.tuning.composite_score.ref_wer
        norm_lat = latency / cfg.tuning.composite_score.ref_latency
        score = (
            cfg.tuning.composite_score.wer_weight * norm_wer
            + cfg.tuning.composite_score.latency_weight * norm_lat
        )

        logger.info(f"Composite Score: {score:.4f}")

        result_entry = {
            "config": config,
            "wer": wer,
            "latency": latency,
            "missed_ratio": missed_ratio,
            "score": score,
        }

        results.append(result_entry)

        if score < best_score:
            best_score = score
            best_config = config

        try:
            with open(history_path, "w") as f:
                json.dump(results, f, indent=4)
            with open(latest_path, "w") as f:
                json.dump(results, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to save results: {e}")

    print("\n" + "=" * 60)
    print("BEST CONFIGURATION")
    print("=" * 60)
    print(json.dumps(best_config, indent=4))
    print(f"\nBest Score: {best_score:.4f}")

    best_result = min(results, key=lambda x: x["score"])
    print(f"\nBest Result Details:")
    print(f"  WER: {best_result['wer']:.4f}")
    print(f"  Latency: {best_result['latency']:.2f}ms")
    print(f"  Missed Ratio: {best_result['missed_ratio']:.2%}")
    print(f"  Score: {best_result['score']:.4f}")

    print(f"\nResults saved to: {latest_path}")
    print(f"History saved to: {history_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to the .ckpt checkpoint file",
    )
    parser.add_argument(
        "--manifest_path",
        type=str,
        default="data/manifests/validation.json",
        help="Path to validation manifest",
    )
    parser.add_argument(
        "--subset_size",
        type=int,
        default=100,
        help="Size of mini validation set for tuning",
    )
    parser.add_argument(
        "--no-threshold-filter",
        action="store_true",
        help="Disable threshold filtering (measure all segments)",
    )
    args = parser.parse_args()

    model_path = args.model_path
    if model_path is None:
        print("No --model_path provided. Searching for the best checkpoint...")
        model_path = find_best_checkpoint()
        if model_path is None:
            print("Error: No checkpoints found in 'checkpoints/' directory.")
            exit(1)
        print(f"Found best checkpoint: {model_path}")

    use_filter = not args.no_threshold_filter
    grid_search(
        model_path,
        args.manifest_path,
        subset_size=args.subset_size,
        use_threshold_filter=use_filter,
    )
