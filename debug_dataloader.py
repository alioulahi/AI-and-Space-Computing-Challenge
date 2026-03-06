import torch
from torch.utils.data import DataLoader
import pandas as pd
import os
import numpy as np
from src.config import Config
from src.dataset import SatelliteDataset
from src.augmentations import get_train_transforms

def check_normalization():
    # Setup paths (mocking if needed, but assuming they exist from train.py)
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
    item = ds[0]
    img = item['image']
    
    print(f"Image shape: {img.shape}")
    print(f"Image tensor type: {img.dtype}")
    print(f"Image min: {img.min()}")
    print(f"Image max: {img.max()}")
    print(f"Image mean: {img.mean()}")
    
    # Check if values are reasonably centered around 0 (normalized) 
    # or if they are tiny (double normalized)
    
    # ImageNet stats: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    # If correctly normalized, ranges should be roughly [-2, 2]
    # If double normalized (divided by 255 twice), values will be weird.
    
    # Let's check manual calculation:
    # 255 / 255 = 1.0. Normalize(1.0) -> (1.0 - 0.485)/0.229 = 2.24
    # 0 / 255 = 0.0. Normalize(0.0) -> (0.0 - 0.485)/0.229 = -2.11
    
    # If double divided:
    # 1.0 / 255 = 0.0039. Normalize(0.0039) -> (0.0039 - 0.485)/0.229 = -2.10
    # So max value would be ~ -2.10 instead of ~2.24
    
    if img.max() < 0:
        print("POSSIBLE DOUBLE NORMALIZATION DETECTED! Max value is negative.")
    elif img.max() < 1.0:
         print("POSSIBLE DOUBLE NORMALIZATION! Max value is < 1.0 (should be > 2 for ImageNet Norm).")
    else:
        print("Normalization looks consistent with ImageNet stats.")

if __name__ == "__main__":
    check_normalization()
