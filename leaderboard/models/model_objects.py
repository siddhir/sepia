from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from sepia.storage.base import FeaturesStorage


@dataclass
class ModelObjects:
    model: torch.nn.Module
    device: str
    dataloader: DataLoader
    storage: FeaturesStorage
