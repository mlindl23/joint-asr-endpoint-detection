import json
import random
import os

INPUT_MANIFEST = "data/raw/train_raw.json"
OUTPUT_MANIFEST = "data/manifests/train_subset.json"
TARGET_HOURS = 300
SEED = 42

def subset_data():
    print(f"Loading {INPUT_MANIFEST}...")
    with open(INPUT_MANIFEST, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    random.seed(SEED)
    random.shuffle(lines)

    selected_lines = []
    total_duration = 0.0
    
    print("Subsetting data...")
    for line in lines:
        entry = json.loads(line)
        duration = entry.get("duration", 0.0)
        
        if duration == 0: 
            # Estimate missing durations so these samples remain in the subset.
            duration = 5.0 

        selected_lines.append(line)
        total_duration += duration

        if total_duration >= TARGET_HOURS * 3600:  
            break
    
    print(f"Total Selected: {len(selected_lines)} utterances")
    print(f"Total Duration: {total_duration / 3600:.2f} hours")

    os.makedirs(os.path.dirname(OUTPUT_MANIFEST), exist_ok=True)
    with open(OUTPUT_MANIFEST, 'w', encoding='utf-8') as f:
        f.writelines(selected_lines)
    print(f"Saved to {OUTPUT_MANIFEST}")

if __name__ == "__main__":
    subset_data()