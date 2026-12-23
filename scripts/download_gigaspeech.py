import argparse
import json
import os
import numpy as np
import soundfile as sf
from tqdm import tqdm
from pathlib import Path
from omegaconf import OmegaConf


def create_dummy_data(data_dir, manifest_path, num_samples=100, target_sr=16000):
    """Create random-noise audio and placeholder transcripts for pipeline checks."""
    print(f"Generating {num_samples} dummy samples in {data_dir}...")
    os.makedirs(data_dir, exist_ok=True)

    manifest = []
    for i in tqdm(range(num_samples)):
        duration = np.random.uniform(1.0, 10.0)
        sr = target_sr
        audio = np.random.uniform(-0.1, 0.1, int(duration * sr))

        filename = f"dummy_{i:05d}.wav"
        filepath = os.path.join(data_dir, filename)
        sf.write(filepath, audio, sr)

        entry = {
            "audio_filepath": os.path.abspath(filepath),
            "text": "this is a dummy sentence for testing pipeline",
            "duration": duration,
            "text_no_preprocessing": "this is a dummy sentence for testing pipeline",
            "text_normalized": "this is a dummy sentence for testing pipeline",
        }
        manifest.append(entry)

    with open(manifest_path, "w", encoding="utf-8") as f:
        for item in manifest:
            f.write(json.dumps(item) + "\n")

    print(f"Dummy manifest saved to {manifest_path}")


def download_real_data(
    data_dir, manifest_path, subset="xs", split="train", target_sr=16000
):
    """Download a LibriSpeech split and write local audio files and a manifest."""
    print(f"Downloading LibriSpeech (clean, {split}) from Hugging Face...")
    print("Note: Downloading LibriSpeech train-clean-360 or dev-clean.")

    try:
        from datasets import load_dataset
    except ImportError:
        print("Error: 'datasets' library not found. Please run 'pip install datasets'.")
        return

    os.makedirs(data_dir, exist_ok=True)

    if split == "train":
        hf_split = "train.360"
    elif split == "validation":
        hf_split = "validation"
    else:
        hf_split = split

    # Stream samples and save decoded audio locally.
    try:
        ds = load_dataset(
            "librispeech_asr",
            "clean",
            split=hf_split,
            streaming=True,
            trust_remote_code=True,
        )
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print(
            "Please ensure you have logged in via 'huggingface-cli login' and accepted the dataset terms."
        )
        return

    manifest = []
    print("Processing and saving audio files...")


    limit = None  
    if subset == "xs":
        limit = 100  

    count = 0

    approx_samples = {
        "train": 104014,
        "validation": 2703,
    }
    total_samples = 100 if subset == "xs" else approx_samples.get(split)

    for item in tqdm(ds, total=total_samples, unit="samples"):
        segment_id = item["id"]  
        text = item[
            "text"
        ].upper()  

        filename = f"{segment_id}.wav"
        filepath = os.path.join(data_dir, filename)

        # Reuse readable local audio files when rebuilding the manifest.
        if os.path.exists(filepath):
            try:
                info = sf.info(filepath)
                entry = {
                    "audio_filepath": os.path.abspath(filepath),
                    "text": text,
                    "duration": info.duration,
                }
                manifest.append(entry)
                count += 1
                if limit and count >= limit:
                    break
                continue
            except Exception:
                pass

        # Accessing the audio field triggers decoding of the streamed sample.
        audio_array = item["audio"]["array"]
        sr = item["audio"]["sampling_rate"]

        if sr != target_sr:
            import librosa

            audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=target_sr)
            sr = target_sr

        sf.write(filepath, audio_array, sr)

        duration = len(audio_array) / sr

        entry = {
            "audio_filepath": os.path.abspath(filepath),
            "text": text,
            "duration": duration,
        }
        manifest.append(entry)

        count += 1
        if limit and count >= limit:
            break

    with open(manifest_path, "w", encoding="utf-8") as f:
        for item in manifest:
            f.write(json.dumps(item) + "\n")

    print(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dummy", action="store_true", help="Generate dummy data for testing"
    )
    parser.add_argument(
        "--subset", type=str, default="m", help="GigaSpeech subset (xs, s, m, l, xl)"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="GigaSpeech split (train, validation, test). Default: train",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download train(m), validation, and test all at once",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).parent
    config_path = script_dir.parent / "config.yaml"
    cfg = OmegaConf.load(config_path)

    if "seed" in cfg:
        np.random.seed(cfg.seed)

    if args.all:
        # Leave test data preparation to the external evaluation pipeline.
        splits_to_process = ["train", "validation"]
    else:
        splits_to_process = [args.split]

    if "tuning" in cfg and "audio" in cfg.tuning:
        target_sr = cfg.tuning.audio.sample_rate
    else:
        target_sr = 16000

    project_root = Path(__file__).parent.parent
    data_root = project_root / "data"
    raw_dir = data_root / "raw"

    for split in splits_to_process:
        manifest_path = raw_dir / f"{split}_raw.json"
        data_dir = raw_dir / "audio"

        if args.dummy:
            create_dummy_data(
                str(data_dir), str(manifest_path), num_samples=200, target_sr=target_sr
            )
        else:
            download_real_data(
                str(data_dir),
                str(manifest_path),
                subset=args.subset,
                split=split,
                target_sr=target_sr,
            )

