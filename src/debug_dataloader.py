import torch
from torch.utils.data import DataLoader
import pandas as pd
import os
import sys
import numpy as np

# Ensure we can import from current directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from dataset import SatelliteDataset
from augmentations import get_train_transforms

def check_normalization():
    # Setup paths
    train_csv_path = os.path.join(Config.PROCESSED_DATA_DIR, "train.csv")
    if not os.path.exists(train_csv_path):
        print(f"Train CSV not found at {train_csv_path}")
        return

    train_df = pd.read_csv(train_csv_path)
    
    # Create dataset with the same transforms as train.py
    ds = SatelliteDataset(
        image_paths=train_df['image_path'].values,
        mask_paths=train_df['mask_path'].values,
        transform=get_train_transforms(),
        preprocessing=None
    )
    
    # Get one item directly
    try:
        item = ds[0]
    except Exception as e:
        print(f"Error loading item: {e}")
        return

    img = item['image']
    
    print(f"Image shape: {img.shape}")
    print(f"Image tensor type: {img.dtype}")
    print(f"Image min: {img.min()}")
    print(f"Image max: {img.max()}")
    print(f"Image mean: {img.mean()}")
    
    if img.max() < 0:
        print("POSSIBLE DOUBLE NORMALIZATION DETECTED! Max value is negative.")
    elif img.max() < 1.0:
         print("POSSIBLE DOUBLE NORMALIZATION! Max value is < 1.0 (should be > 2 for ImageNet Norm).")
    else:
        print("Normalization looks consistent with ImageNet stats.")

if __name__ == "__main__":
    check_normalization()
