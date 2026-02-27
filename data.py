# data.py

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoTokenizer
from datasets import load_dataset
from PIL import Image

DATASET_NAME = "itsanmolgupta/mimic-cxr-dataset"

class MIMICMultimodalDataset(Dataset):
    def __init__(self, hf_dataset, modality, tokenizer=None, transform=None, max_len=256):
        self.dataset = hf_dataset
        self.modality = modality
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_len = max_len

    def __len__(self):
        return len(self.dataset)

    def generate_label(self, impression_text):
        """
        Weak supervision:
        - 1 = 'normal' if impression contains "no acute"
        - 0 = otherwise (abnormal or missing)
        """
        if not impression_text:
            return 0
        if "no acute" in impression_text.lower():
            return 1
        return 0

    def __getitem__(self, idx):
        row = self.dataset[idx]

        # ------------------------
        # Image branch
        # ------------------------
        image = row.get("image", None)
        findings = row.get("findings", "")
        impression = row.get("impression", "")

        # generate label from impression
        label = torch.tensor(self.generate_label(impression), dtype=torch.long)

        if self.modality == "image":
            if image is None:
                # fallback to blank image
                image = Image.new("RGB", (512, 512))
            if not isinstance(image, Image.Image):
                image = Image.fromarray(image)
            image = image.convert("RGB")
            if self.transform:
                image = self.transform(image)
            return image, label

        # ------------------------
        # Text branch
        # ------------------------
        else:
            full_text = (findings or "") + " " + (impression or "")
            full_text = full_text.strip()
            encoding = self.tokenizer(
                full_text,
                padding="max_length",
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt"
            )
            return {
                "input_ids": encoding["input_ids"].squeeze(),
                "attention_mask": encoding["attention_mask"].squeeze(),
                "label": label,
            }


def load_data(config, client_id, modality):
    """
    Load a deterministic shard of the dataset for a given client.
    """
    batch_size = config["training"]["batch_size"]
    num_clients = config["federated"]["num_clients"]
    max_len = config["data"]["max_seq_len"]

    # Load HuggingFace dataset
    dataset = load_dataset(DATASET_NAME, split="train").shuffle(seed=42)

    # Deterministic shard for federated simulation
    shard_size = len(dataset) // num_clients
    start = client_id * shard_size
    end = start + shard_size
    dataset_shard = dataset.select(range(start, end))

    # Image transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # Text tokenizer
    tokenizer = None
    if modality == "text":
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    # Wrap in multimodal dataset
    fed_dataset = MIMICMultimodalDataset(
        hf_dataset=dataset_shard,
        modality=modality,
        tokenizer=tokenizer,
        transform=transform,
        max_len=max_len
    )

    loader = DataLoader(
        fed_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    return loader