# model.py

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================
# Image Encoder (Client-side)
# =====================================

class SmallCNNEncoder(nn.Module):
    def __init__(self, feature_dim=128):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3)

        # Input assumed 224x224
        self.fc = nn.Linear(64 * 54 * 54, feature_dim)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 222 -> 111
        x = self.pool(F.relu(self.conv2(x)))   # 109 -> 54
        x = torch.flatten(x, 1)
        return self.fc(x)


# =====================================
# Text Encoder (Client-side)
# =====================================

class SmallTextEncoder(nn.Module):
    def __init__(self, vocab_size=30522, embed_dim=128, feature_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.fc = nn.Linear(embed_dim, feature_dim)

    def forward(self, input_ids, attention_mask=None):
        """
        input_ids: (batch_size, seq_len)
        attention_mask: optional, not used in this small encoder
        """
        x = self.embedding(input_ids)  # (batch, seq, embed)
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1)  # mask padded tokens
        x = x.mean(dim=1)  # mean pooling
        return self.fc(x)

# =====================================
# Fusion Transformer (Server-side)
# =====================================

class FusionTransformer(nn.Module):
    def __init__(
        self,
        feature_dim=128,
        hidden=256,
        num_heads=4,
        num_layers=2,
        num_classes=10,
    ):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=hidden,
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, img_feat, txt_feat):

        x = torch.stack([img_feat, txt_feat], dim=1)
        x = self.transformer(x)
        x = x.mean(dim=1)

        return self.classifier(x)