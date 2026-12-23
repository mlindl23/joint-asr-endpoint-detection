import json
import random
import os
import numpy as np
from tqdm import tqdm
from pydub import AudioSegment
from omegaconf import OmegaConf
from pathlib import Path
from pydub.generators import WhiteNoise


def generate_noise(noise_type, duration_ms, sample_rate=16000, dataset_pool=None):
    """Generate synthetic approximations of background noise."""
    num_samples = int((duration_ms / 1000.0) * sample_rate)

    if noise_type == "white":
        noise = np.random.normal(0, 1, num_samples)

    elif noise_type in ["traffic", "wind_rain", "fan_noise"]:
        # Approximate low-frequency background noise with integrated white noise.
        white = np.random.normal(0, 1, num_samples)
        noise = np.cumsum(white)
        noise = noise / (np.max(np.abs(noise)) + 1e-9)

    elif noise_type in ["office", "household", "construction"]:
        # Approximate intermittent background sounds with impulses and low-level noise.
        noise = np.zeros(num_samples)
        num_clicks = int(duration_ms / 200) + 1  
        indices = np.random.randint(0, num_samples, num_clicks)
        noise[indices] = np.random.uniform(-1, 1, num_clicks)

        hum = np.random.normal(0, 0.1, num_samples)
        noise += hum

    elif noise_type == "music":
        # Use synthetic tones as a proxy for music.
        t = np.linspace(0, duration_ms / 1000.0, num_samples)
        freqs = [261.63, 329.63, 392.00, 523.25]  
        noise = sum(np.sin(2 * np.pi * f * t) for f in freqs)
        noise = noise / len(freqs)

    elif noise_type in ["babble", "cafe"] and dataset_pool:
        noise = np.zeros(num_samples)
        noise = np.random.normal(0, 1, num_samples)
    else:
        noise = np.random.normal(0, 1, num_samples)

    return noise


def create_concatenated_dataset(
    input_manifest, output_manifest, output_audio_dir, config_key, cfg
):
    os.makedirs(output_audio_dir, exist_ok=True)
    group_cfg = cfg.augmentation[config_key]
    target_sr = cfg.tuning.audio.sample_rate

    with open(input_manifest, "r") as f:
        data = [json.loads(line) for line in f]
    random.shuffle(data)

    new_manifest = []

    idx = 0
    chunk_id = 0

    pbar = tqdm(total=len(data))

    while idx < len(data):
        target_n = random.randint(*group_cfg.n_concat)

        chunk = []
        current_dur_ms = 0

        # Limit concatenated audio to 20 seconds unless a single utterance already exceeds it.
        temp_idx = idx
        while len(chunk) < target_n and temp_idx < len(data):
            item = data[temp_idx]
            item_dur_ms = item["duration"] * 1000.0
            # Reserve the maximum silence duration when estimating the chunk length.
            silence_est = group_cfg.silence_ms[1] if len(chunk) > 0 else 0

            if current_dur_ms + silence_est + item_dur_ms > 20000:
                # Accept an oversized first utterance so the input cursor can advance.
                if len(chunk) == 0:
                    chunk.append(item)
                    temp_idx += 1
                break

            current_dur_ms += silence_est + item_dur_ms
            chunk.append(item)
            temp_idx += 1

        n_concat = len(chunk)
        idx = temp_idx
        pbar.update(n_concat)

        if not chunk:
            break

        combined_audio = AudioSegment.empty()
        combined_text = []

        boundaries = []
        silence_durations = []

        current_time_ms = 0

        for i, item in enumerate(chunk):
            audio_path = item["audio_filepath"]
            segment = AudioSegment.from_file(audio_path)

            if i > 0:
                sil_len = random.randint(*group_cfg.silence_ms)

                # Mix quiet ambient noise into some gaps instead of using only digital silence.
                if random.random() < 0.8:
                    silence_base = AudioSegment.silent(duration=sil_len)
                    noise_gen = WhiteNoise().to_audio_segment(duration=sil_len)

                    target_db = random.uniform(-60, -30)
                    change_in_db = target_db - noise_gen.dBFS
                    noise_gen = noise_gen.apply_gain(change_in_db)

                    silence = silence_base.overlay(noise_gen)
                else:
                    silence = AudioSegment.silent(duration=sil_len)

                combined_audio += silence
                current_time_ms += sil_len
                silence_durations.append(sil_len)

            start_ms = current_time_ms
            combined_audio += segment
            end_ms = current_time_ms + len(segment)
            current_time_ms = end_ms

            boundaries.append([start_ms / 1000.0, end_ms / 1000.0])  
            combined_text.append(item["text"])

        noise_level = random.uniform(*group_cfg.noise_db)

        noise_types = group_cfg.get("noise_types", ["white"])
        selected_noise_type = random.choice(noise_types)

        if selected_noise_type in ["babble", "cafe"]:
            babble_audio = AudioSegment.silent(duration=len(combined_audio))
            num_voices = random.randint(3, 5)
            for _ in range(num_voices):
                other_item = random.choice(data)
                other_seg = AudioSegment.from_file(other_item["audio_filepath"])

                # Repeat or trim background speech to match the foreground duration.
                if len(other_seg) < len(combined_audio):
                    loop_count = int(len(combined_audio) / len(other_seg)) + 1
                    other_seg = other_seg * loop_count
                other_seg = other_seg[: len(combined_audio)]

                babble_audio = babble_audio.overlay(other_seg - 10)

            noise_segment = babble_audio

        elif selected_noise_type == "white":
            noise_segment = WhiteNoise().to_audio_segment(duration=len(combined_audio))

        else:
            noise_arr = generate_noise(
                selected_noise_type, len(combined_audio), sample_rate=target_sr
            )

            # Clip before converting to integer PCM to avoid overflow.
            noise_arr = np.clip(noise_arr, -1.0, 1.0)

            noise_arr = (noise_arr * 32767).astype(np.int16)
            noise_segment = AudioSegment(
                noise_arr.tobytes(), frame_rate=target_sr, sample_width=2, channels=1
            )

        noise_segment = noise_segment.apply_gain(noise_level)
        combined_audio = combined_audio.overlay(noise_segment)

        out_filename = f"{config_key}_{chunk_id:06d}.wav"
        out_path = os.path.join(output_audio_dir, out_filename)
        combined_audio.export(out_path, format="wav")

        entry = {
            "audio_filepath": out_path,
            "duration": len(combined_audio) / 1000.0,
            "text": " ".join(
                combined_text
            ),  
            "texts": combined_text,  
            "boundaries": boundaries,  # Utterance start and end times in seconds.
            "silence_durations": silence_durations,  # Inter-utterance silence durations in milliseconds.
        }
        new_manifest.append(entry)
        chunk_id += 1

    with open(output_manifest, "w") as f:
        for item in new_manifest:
            f.write(json.dumps(item) + "\n")


if __name__ == "__main__":
    script_dir = Path(__file__).parent
    config_path = script_dir.parent / "config.yaml"
    cfg = OmegaConf.load(config_path)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    project_root = Path(__file__).parent.parent
    data_root = project_root / "data"
    manifest_dir = data_root / "manifests"
    processed_dir = data_root / "processed"

    os.makedirs(processed_dir, exist_ok=True)

    create_concatenated_dataset(
        str(manifest_dir / "train_raw.json"),  
        str(manifest_dir / "train.json"),  
        str(processed_dir / "train_audio"),
        "default",
        cfg,
    )

    create_concatenated_dataset(
        str(manifest_dir / "validation_raw.json"),
        str(manifest_dir / "validation.json"),
        str(processed_dir / "validation_audio"),
        "default",
        cfg,
    )
