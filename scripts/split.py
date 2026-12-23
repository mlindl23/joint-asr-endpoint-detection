import json
import random
import os
from pathlib import Path
from omegaconf import OmegaConf


def subset_and_split():
    script_dir = Path(__file__).parent
    config_path = script_dir.parent / "config.yaml"
    cfg = OmegaConf.load(config_path)

    input_manifest = cfg.data_prep.input_manifest
    output_dir = cfg.data_prep.output_dir
    target_hours = cfg.data_prep.target_hours

    os.makedirs(output_dir, exist_ok=True)

    with open(input_manifest, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    random.seed(cfg.seed)
    random.shuffle(data)

    accumulated_duration = 0
    subset_data = []
    for item in data:
        if accumulated_duration >= target_hours * 3600:
            break
        subset_data.append(item)
        accumulated_duration += item["duration"]

    print(
        f"Selected {len(subset_data)} samples, Total duration: {accumulated_duration/3600:.2f} hours"
    )

    train_set = subset_data

    # Use the separate validation manifest rather than splitting the training subset.
    base_dir = os.path.dirname(input_manifest)
    val_manifest_path = os.path.join(base_dir, "validation_raw.json")

    if not os.path.exists(val_manifest_path):
        raise FileNotFoundError(
            f"Validation manifest not found at {val_manifest_path}. Please run 'python scripts/download_gigaspeech.py --subset m --split validation'"
        )
    with open(val_manifest_path, "r", encoding="utf-8") as f:
        val_set = [json.loads(line) for line in f]

    for name, items in [
        (cfg.data_prep.manifest_names.train_raw, train_set),
        (cfg.data_prep.manifest_names.validation_raw, val_set),
    ]:
        with open(os.path.join(output_dir, name), "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")

    print(f"Saved raw manifests to {output_dir}")


if __name__ == "__main__":
    subset_and_split()
