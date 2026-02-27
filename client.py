# client.py

import sys
import time
import yaml
import torch
import flwr as fl
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import OrderedDict

from data import load_data
from model import SmallCNNEncoder, SmallTextEncoder
from benchmark import run_benchmark  # make sure benchmark.py has run_benchmark function

# -----------------------------
# Load config
# -----------------------------
with open("config.yml", "r") as f:
    config = yaml.safe_load(f)

client_id = int(sys.argv[1])
num_clients = config["federated"]["num_clients"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Client {client_id} running on {device}")

# -----------------------------
# Determine modality
# -----------------------------
if client_id < num_clients // 2:
    modality = "image"
else:
    modality = "text"
print(f"Client {client_id} modality: {modality}")

# -----------------------------
# Load data
# -----------------------------
train_loader = load_data(config, client_id, modality)

# -----------------------------
# Build model
# -----------------------------
if modality == "image":
    model = SmallCNNEncoder(feature_dim=config["feature_dim"])
else:
    model = SmallTextEncoder(feature_dim=config["feature_dim"])

model.to(device)
optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])
criterion = nn.CrossEntropyLoss()

# -----------------------------
# Benchmark (optional)
# -----------------------------
estimated_time = None
if config.get("run_benchmark_first", True):
    print("Running benchmark...")
    estimated_time, _ = run_benchmark(model, train_loader, device)
    print(f"Estimated local epoch time: {estimated_time:.2f}s")

# -----------------------------
# Flower client
# -----------------------------
class FusionClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        # For feature-level fusion, we return features from a forward pass
        features_list = []
        labels_list = []
        model.eval()
        with torch.no_grad():
            for batch in train_loader:
                if modality == "image":
                    inputs, labels = batch
                    inputs, labels = inputs.to(device), labels.to(device)
                    feats = model(inputs)
                else:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["label"].to(device)
                    feats = model(input_ids, attention_mask)
                features_list.append(feats.cpu().numpy())
                labels_list.append(labels.cpu().numpy())

        # concatenate all features/labels
        features = np.concatenate(features_list, axis=0)
        labels = np.concatenate(labels_list, axis=0)
        return [features, labels]  # Flower receives as parameters

    def set_parameters(self, parameters):
        # No-op: clients do not receive model weights in this setup
        pass

    def fit(self, parameters, config):
        # Local training (optional)
        # For this feature-level approach, we just return features
        return self.get_parameters(config), len(train_loader.dataset), {}

    def evaluate(self, parameters, config):
        # Optional evaluation (can be left empty)
        return 0.0, len(train_loader.dataset), {"accuracy": 0.0}

# -----------------------------
# Start client
# -----------------------------
fl.client.start_numpy_client(
    server_address=config["federated"]["server_address"],
    client=FusionClient()
)