import os
import json


def create_mini_manifest(src_path, dst_path, num_samples):
    if not os.path.exists(src_path):
        print(f"Source manifest not found: {src_path}")
        return

    print(f"Creating mini manifest: {dst_path} ({num_samples} samples)")
    with open(src_path, "r", encoding="utf-8") as f_in, open(
        dst_path, "w", encoding="utf-8"
    ) as f_out:

        count = 0
        for line in f_in:
            if count >= num_samples:
                break
            f_out.write(line)
            count += 1
    print("Done.")


if __name__ == "__main__":
    base_dir = "data/manifests"
    os.makedirs(base_dir, exist_ok=True)

    create_mini_manifest(
        os.path.join(base_dir, "train.json"),
        os.path.join(base_dir, "train_mini.json"),
        100,
    )

    create_mini_manifest(
        os.path.join(base_dir, "validation.json"),
        os.path.join(base_dir, "val_mini.json"),
        20,
    )

