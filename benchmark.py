# benchmark.py

import time
import torch
import torch.nn.functional as F

def run_benchmark(model, loader, device, epochs=1):
    """
    Measures the approximate time to process one epoch of the local dataset.
    Works for both image and text batches.
    Returns:
        total_time: total seconds for all batches
        time_per_sample: seconds per sample
    """
    model.train()
    start_time = time.time()
    for _ in range(epochs):
        for batch in loader:
            # Image modality
            if isinstance(batch, (tuple, list)):
                inputs, labels = batch
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = F.cross_entropy(outputs, labels)
            # Text modality
            else:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)
                outputs = model(input_ids, attention_mask)
                loss = F.cross_entropy(outputs, labels)

            loss.backward()
            # optional: clear gradients
            model.zero_grad()

    end_time = time.time()
    total_time = end_time - start_time
    samples = len(loader.dataset)
    time_per_sample = total_time / samples if samples > 0 else 0.0
    return total_time, time_per_sample