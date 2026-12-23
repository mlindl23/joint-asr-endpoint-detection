import json
import argparse


def filter_validation_manifest(input_path, output_path, min_ratio=1.5):
    """Filter samples by an estimated encoder-frame-to-token ratio."""
    print(f"Filtering {input_path} -> {output_path} (min_ratio={min_ratio})")

    with open(input_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    filtered = []
    removed = 0

    for item in data:
        duration = item.get("duration", 0)
        text_len = len(item.get("text", "").split())

        frames = (duration * 100) // 4  # Assume a 10 ms frame hop and fourfold encoder subsampling.
        tokens = text_len * 1.3  # Estimate subword tokens from the word count.

        ratio = frames / max(tokens, 1)

        if ratio >= min_ratio:
            filtered.append(item)
        else:
            removed += 1

    print(f"\nFiltered: {len(filtered)}/{len(data)} kept, {removed} removed")

    with open(output_path, "w", encoding="utf-8") as f:
        for item in filtered:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved filtered manifest to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input manifest path")
    parser.add_argument("--output", required=True, help="Output manifest path")
    parser.add_argument(
        "--min_ratio", type=float, default=1.5, help="Minimum frame/token ratio"
    )
    args = parser.parse_args()

    filter_validation_manifest(args.input, args.output, args.min_ratio)
