# server.py

import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import flwr as fl
from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters
from model import FusionTransformer

# -----------------------------
# Load config
# -----------------------------
with open("config.yml", "r") as f:
    config = yaml.safe_load(f)

DEVICE = torch.device(config.get("server_device", "cuda"))
FEATURE_DIM = config["feature_dim"]

# -----------------------------
# Build fusion model
# -----------------------------
fusion_model = FusionTransformer(
    feature_dim=FEATURE_DIM,
    hidden=config["model"]["fusion_hidden"],
    num_heads=config["model"]["transformer_heads"],
    num_layers=config["model"]["transformer_layers"],
    num_classes=config["model"].get("num_classes", 2)
).to(DEVICE)

optimizer = optim.Adam(fusion_model.parameters(), lr=config["learning_rate"])
criterion = nn.CrossEntropyLoss()

# -----------------------------
# Custom Strategy: Feature Aggregation
# -----------------------------
class FeatureAggregationStrategy(fl.server.strategy.FedAvg):

    def aggregate_fit(self, server_round, results, failures):
        """
        Aggregate client features for all clients (no sampling).
        """
        if not results:
            print("No client results received.")
            return None

        img_feats = []
        txt_feats = []
        labels = []

        # Iterate over all clients
        for i, (client, fit_res) in enumerate(results):
            # Deserialize Parameters object to NumPy arrays
            feats_np, labs_np = parameters_to_ndarrays(fit_res.parameters)

            feats = torch.tensor(feats_np, dtype=torch.float)
            labs = torch.tensor(labs_np, dtype=torch.long)

            # Determine modality by client index
            if i < config["federated"]["num_clients"] // 2:
                if len(feats) > 0:
                    img_feats.append(feats)
            else:
                if len(feats) > 0:
                    txt_feats.append(feats)

            if len(labs) > 0:
                labels.append(labs)

            print(f"Client {i} | Samples: {len(labs)}")

        # -----------------------------
        # Check for empty features
        # -----------------------------
        if not img_feats or not txt_feats or not labels:
            print("Warning: empty features received. Skipping aggregation.")
            # Return empty parameters + metrics to satisfy Flower
            return ndarrays_to_parameters([]), {}

        img_feats = torch.cat(img_feats, dim=0).to(DEVICE)
        txt_feats = torch.cat(txt_feats, dim=0).to(DEVICE)
        labels = torch.cat(labels, dim=0).to(DEVICE)

        # -----------------------------
        # Fusion forward + backward
        # -----------------------------
        fusion_model.train()
        optimizer.zero_grad()

        # Stack image and text features as sequence length 2
        x = torch.stack([img_feats, txt_feats], dim=1)
        outputs = fusion_model(x[:, 0, :], x[:, 1, :])
        loss = criterion(outputs, labels[:len(outputs)])
        loss.backward()
        optimizer.step()

        # Compute accuracy
        acc = (outputs.argmax(1) == labels[:len(outputs)]).float().mean()
        print(f"[Round {server_round}] Fusion Loss: {loss.item():.4f} | Acc: {acc:.4f}")

        # -----------------------------
        # Return empty parameters + metrics to satisfy Flower
        # -----------------------------
        metrics = {"fusion_loss": loss.item(), "fusion_acc": acc.item()}
        return ndarrays_to_parameters([]), metrics


# -----------------------------
# Start Flower server
# -----------------------------
strategy = FeatureAggregationStrategy()

fl.server.start_server(
    server_address="0.0.0.0:8080",
    config=fl.server.ServerConfig(num_rounds=config["num_rounds"]),
    strategy=strategy
)