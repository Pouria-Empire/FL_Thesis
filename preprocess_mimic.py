import os
import pandas as pd

DATA_DIR = os.path.join("data", "mimic")
OUTPUT_FILE = os.path.join(DATA_DIR, "mimic_multimodal.csv")

def main():
    metadata_path = os.path.join(DATA_DIR, "mimic-cxr-2.0.0-metadata.csv")

    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"\n❌ Could not find: {metadata_path}\n"
            "Make sure your MIMIC files are inside data/mimic/\n"
        )

    print("Loading metadata...")
    metadata = pd.read_csv(metadata_path)

    print("Processing rows...")
    rows = []

    for _, row in metadata.iterrows():
        subject_id = row["subject_id"]
        study_id = row["study_id"]
        dicom_id = row["dicom_id"]

        # Construct image path
        image_path = os.path.join(
            DATA_DIR,
            "files",
            f"p{str(subject_id)[:2]}",
            f"p{subject_id}",
            f"s{study_id}",
            f"{dicom_id}.jpg",
        )

        if not os.path.exists(image_path):
            continue

        # Example label
        label = row.get("ViewPosition", "UNKNOWN")

        rows.append({
            "subject_id": subject_id,
            "study_id": study_id,
            "image_path": image_path,
            "text": f"Radiology study {study_id}",
            "label": label
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"\n✅ Created multimodal dataset: {OUTPUT_FILE}")
    print(f"Total samples: {len(df)}")

if __name__ == "__main__":
    main()