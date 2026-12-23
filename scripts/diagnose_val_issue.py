"""Inspect audio manifests for duration, text, and estimated CTC alignment issues."""

import json
import librosa
import numpy as np
from pathlib import Path
import argparse


def analyze_manifest(manifest_path, sample_rate=16000, max_samples=None):
    """Report audio loading issues and approximate frame-to-token constraints."""

    print(f"\n{'='*80}")
    print(f"Analyzing: {manifest_path}")
    print(f"{'='*80}\n")

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    if max_samples:
        data = data[:max_samples]

    print(f"Total samples: {len(data)}\n")

    durations = []
    text_lengths = []
    frame_to_text_ratios = []
    issues = []

    for idx, item in enumerate(data):
        audio_path = item["audio_filepath"]
        text = item.get("text", "")

        try:
            audio, sr = librosa.load(audio_path, sr=sample_rate)
            duration = len(audio) / sample_rate
            durations.append(duration)
        except Exception as e:
            issues.append(
                {"idx": idx, "type": "LOAD_ERROR", "path": audio_path, "error": str(e)}
            )
            continue

        text_len = len(text.split())
        text_lengths.append(text_len)

        # Estimate encoder frames using a 10 ms hop and fourfold subsampling.
        num_frames = len(audio) // 160  
        num_frames_after_subsample = num_frames // 4  

        # Flag samples with fewer estimated encoder frames than text tokens.
        # Approximate subword token counts from word counts.
        approx_tokens = int(text_len * 1.3)

        ratio = num_frames_after_subsample / max(approx_tokens, 1)
        frame_to_text_ratios.append(ratio)

        if ratio < 1.0:
            issues.append(
                {
                    "idx": idx,
                    "type": "CTC_LENGTH_MISMATCH",
                    "path": audio_path,
                    "duration": duration,
                    "text_words": text_len,
                    "approx_tokens": approx_tokens,
                    "frames_after_subsample": num_frames_after_subsample,
                    "ratio": ratio,
                    "text_preview": text[:100],
                }
            )

        if duration < 0.25:
            issues.append(
                {
                    "idx": idx,
                    "type": "TOO_SHORT",
                    "path": audio_path,
                    "duration": duration,
                    "text": text,
                }
            )

        if duration > 30:
            issues.append(
                {
                    "idx": idx,
                    "type": "TOO_LONG",
                    "path": audio_path,
                    "duration": duration,
                    "text_words": text_len,
                }
            )

        if text_len == 0:
            issues.append(
                {
                    "idx": idx,
                    "type": "EMPTY_TEXT",
                    "path": audio_path,
                    "duration": duration,
                }
            )

        if text_len > 200:
            issues.append(
                {
                    "idx": idx,
                    "type": "VERY_LONG_TEXT",
                    "path": audio_path,
                    "duration": duration,
                    "text_words": text_len,
                }
            )

    print("=" * 80)
    print("STATISTICS")
    print("=" * 80)
    print(f"\nDuration (seconds):")
    print(f"  Min:    {min(durations):.2f}")
    print(f"  Max:    {max(durations):.2f}")
    print(f"  Mean:   {np.mean(durations):.2f}")
    print(f"  Median: {np.median(durations):.2f}")

    print(f"\nText length (words):")
    print(f"  Min:    {min(text_lengths)}")
    print(f"  Max:    {max(text_lengths)}")
    print(f"  Mean:   {np.mean(text_lengths):.1f}")
    print(f"  Median: {np.median(text_lengths):.1f}")

    print(f"\nFrame/Token ratio (after subsampling):")
    print(f"  Min:    {min(frame_to_text_ratios):.2f}")
    print(f"  Max:    {max(frame_to_text_ratios):.2f}")
    print(f"  Mean:   {np.mean(frame_to_text_ratios):.2f}")
    print(f"  Median: {np.median(frame_to_text_ratios):.2f}")
    print(f"  Note: Ratio < 1.0 means CTC will likely fail!")

    print(f"\n{'='*80}")
    print(f"ISSUES FOUND: {len(issues)}")
    print(f"{'='*80}\n")

    issue_types = {}
    for issue in issues:
        issue_type = issue["type"]
        issue_types[issue_type] = issue_types.get(issue_type, 0) + 1

    for issue_type, count in sorted(issue_types.items(), key=lambda x: -x[1]):
        print(f"{issue_type}: {count} samples")

    print(f"\n{'='*80}")
    print("DETAILED ISSUES (first 20)")
    print(f"{'='*80}\n")

    for i, issue in enumerate(issues[:20]):
        print(f"\n[{i+1}] Sample #{issue['idx']} - {issue['type']}")
        print(f"    Path: {issue['path']}")
        for key, value in issue.items():
            if key not in ["idx", "type", "path"]:
                print(f"    {key}: {value}")

    print(f"\n{'='*80}")
    print("RECOMMENDATIONS")
    print(f"{'='*80}\n")

    ctc_issues = [i for i in issues if i["type"] == "CTC_LENGTH_MISMATCH"]
    if ctc_issues:
        print(f"🔴 CRITICAL: {len(ctc_issues)} samples have frame/token ratio < 1.0")
        print(f"   This WILL cause CTC loss explosion!")
        print(f"   Solutions:")
        print(f"   1. Filter out these samples from validation set")
        print(f"   2. Reduce subsampling rate (if possible)")
        print(f"   3. Check if text transcription is correct")

        ctc_issues_sorted = sorted(ctc_issues, key=lambda x: x["ratio"])
        print(f"\n   Worst 5 samples:")
        for i, issue in enumerate(ctc_issues_sorted[:5]):
            print(f"   [{i+1}] Sample #{issue['idx']}: ratio={issue['ratio']:.3f}")
            print(f"       {issue['duration']:.2f}s audio, {issue['text_words']} words")
            print(f"       Text: {issue.get('text_preview', 'N/A')}")

    empty_text = len([i for i in issues if i["type"] == "EMPTY_TEXT"])
    if empty_text:
        print(f"\n⚠️  {empty_text} samples have empty text - remove these!")

    too_short = len([i for i in issues if i["type"] == "TOO_SHORT"])
    if too_short:
        print(f"\n⚠️  {too_short} samples are < 0.25s - may cause instability")

    too_long = len([i for i in issues if i["type"] == "TOO_LONG"])
    if too_long:
        print(f"\n⚠️  {too_long} samples are > 30s - may cause OOM or slow training")

    print("\n")

    return issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=str,
        required=True,
        help="Path to manifest file (train.json or validation.json)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to analyze (default: all)",
    )
    parser.add_argument(
        "--sample_rate", type=int, default=16000, help="Audio sample rate"
    )

    args = parser.parse_args()

    issues = analyze_manifest(
        args.manifest, sample_rate=args.sample_rate, max_samples=args.max_samples
    )

    output_file = Path(args.manifest).stem + "_issues.json"
    with open(output_file, "w") as f:
        json.dump(issues, f, indent=2, ensure_ascii=False)

    print(f"Issues saved to: {output_file}")
