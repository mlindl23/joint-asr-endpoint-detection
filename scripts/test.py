import argparse
import json
import os
import torch
import logging
from omegaconf import OmegaConf
from pathlib import Path
import sys
import pytorch_lightning as pl
from datetime import datetime

sys.path.append(os.path.dirname(__file__))  
sys.path.append(str(Path(__file__).parent.parent / "src"))  
from models import ContextAwareESPnetModel
from tune import evaluate_configuration, find_best_checkpoint  

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_best_model(model_path, tuning_results_path, test_manifest_path=None):
    script_dir = Path(__file__).parent
    config_path = script_dir.parent / "config.yaml"
    global_cfg = OmegaConf.load(config_path)

    if "seed" in global_cfg:
        pl.seed_everything(global_cfg.seed)

    # Prefer the supplied test manifest over the configured default.
    if test_manifest_path is None:
        test_manifest_path = global_cfg.tuning.eval_manifest

    if not test_manifest_path:
        logger.error(
            "Test manifest path is not provided. Please set 'eval_manifest' in config.yaml or use --test_manifest argument."
        )
        return

    if not os.path.exists(test_manifest_path):
        logger.error(f"Test manifest not found at {test_manifest_path}")
        return

    if not os.path.exists(tuning_results_path):
        logger.error(
            f"Tuning results not found at {tuning_results_path}. Please run 'python scripts/tune.py ...' first."
        )
        return

    logger.info(f"Loading tuning results from {tuning_results_path}...")
    with open(tuning_results_path, "r") as f:
        results = json.load(f)

    best_result = min(results, key=lambda x: x["score"])
    best_config = best_result["config"]

    logger.info(
        f"Loaded Best Configuration from tuning: {json.dumps(best_config, indent=4)}"
    )

    if not os.path.exists(model_path):
        logger.error(f"Model not found at {model_path}")
        return

    logger.info(f"Loading model from {model_path}...")
    model = ContextAwareESPnetModel.load_from_checkpoint(
        model_path,
        map_location="cuda" if torch.cuda.is_available() else "cpu",
        weights_only=False,
    )
    model.eval()
    model.freeze()

    logger.info(f"Starting FINAL evaluation on {test_manifest_path}...")
    wer, latency, missed_ratio = evaluate_configuration(
        model, test_manifest_path, best_config, global_cfg
    )

    print("\n=== Final Test Results ===")
    print(f"Configuration Used: {json.dumps(best_config, indent=4)}")
    print(f"WER: {wer:.4f}")
    print(f"Latency: {latency:.2f} ms")
    print(f"Missed Segments Ratio: {missed_ratio:.2%}")

    results_data = {
        "wer": wer,
        "latency": latency,
        "missed_ratio": missed_ratio,
        "config": best_config,
    }
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_path = f"results/test_results_{timestamp}.json"
    with open(output_path, "w") as f:
        json.dump(results_data, f, indent=4)
    logger.info(f"Saved test results to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path", type=str, default=None, help="Path to .ckpt checkpoint"
    )
    parser.add_argument(
        "--tuning_results",
        type=str,
        default="results/tuning_results.json",
        help="Path to tuning results json",
    )
    parser.add_argument(
        "--test_manifest", type=str, default=None, help="Override test manifest path"
    )

    args = parser.parse_args()

    model_path = args.model_path
    if model_path is None:
        print(
            "No --model_path provided. Searching for the best checkpoint (lowest val_loss)..."
        )
        model_path = find_best_checkpoint()
        if model_path is None:
            print("Error: No checkpoints found in 'checkpoints/' directory.")
            exit(1)
        print(f"Found best checkpoint: {model_path}")

    test_best_model(model_path, args.tuning_results, args.test_manifest)
