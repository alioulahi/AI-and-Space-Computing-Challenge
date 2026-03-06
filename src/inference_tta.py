import torch
import cv2
import numpy as np
import os
from tqdm import tqdm
from torch.utils.data import DataLoader
from config import Config
from dataset import SatelliteDataset
from augmentations import get_val_transforms
from model import get_model
from utils import IoUScore
import pandas as pd
import argparse

def tta_inference(model, image_tensor):
    """
    Performs Test Time Augmentation (TTA) on a single image tensor.
    Augmentations:
    1. Original
    2. Horizontal Flip
    3. Vertical Flip
    4. Both Flips (Rotate 180)
    """
    preds = []
    
    # 1. Original
    with torch.no_grad():
        logits = model(image_tensor)
        preds.append(torch.sigmoid(logits))
        
    # 2. Horizontal Flip
    img_hflip = torch.flip(image_tensor, [3])
    with torch.no_grad():
        logits = model(img_hflip)
        pred = torch.sigmoid(logits)
        preds.append(torch.flip(pred, [3]))
        
    # 3. Vertical Flip
    img_vflip = torch.flip(image_tensor, [2])
    with torch.no_grad():
        logits = model(img_vflip)
        pred = torch.sigmoid(logits)
        preds.append(torch.flip(pred, [2]))
        
    # 4. Rotate 180 (H + V Flip)
    img_rot180 = torch.flip(image_tensor, [2, 3])
    with torch.no_grad():
        logits = model(img_rot180)
        pred = torch.sigmoid(logits)
        preds.append(torch.flip(pred, [2, 3]))
        
    # Average predictions
    avg_pred = torch.stack(preds).mean(dim=0)
    return avg_pred

def run_tta_validation(model_path):
    device = Config.DEVICE
    print(f"Using device: {device}")
    
    # Load Model
    model = get_model(encoder_name=Config.ENCODER, classes=Config.NUM_CLASSES)
    model.to(device)
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return

    checkpoint = torch.load(model_path, map_location=device)
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()
    
    # Load Validation Data
    val_csv = os.path.join(Config.PROCESSED_DATA_DIR, "val.csv")
    val_df = pd.read_csv(val_csv)
    
    val_dataset = SatelliteDataset(
        image_paths=val_df['image_path'].values,
        mask_paths=val_df['mask_path'].values,
        transform=get_val_transforms(),
        preprocessing=None
    )
    
    # Metric (IoU)
    from src.utils import IoUScore
    iou_fn = IoUScore()
    running_iou = 0.0
    
    print(f"Running TTA Inference on {len(val_dataset)} images...")
    
    # Manual loop to handle one by one for TTA
    for i in tqdm(range(len(val_dataset))):
        sample = val_dataset[i]
        image_tensor = sample['image'].to(device).unsqueeze(0) # (1, C, H, W)
        true_mask = sample['mask'].to(device).unsqueeze(0) # (1, 1, H, W)
        
        # Run TTA
        avg_pred = tta_inference(model, image_tensor)
        
        # Calculate IoU
        # TTA returns prob, IoU expects logits or we modify utils
        # Our IoU utils applies sigmoid. Since avg_pred is already sigmoid, we need to handle that.
        # Quick hack: Inverse sigmoid or adjust IoU function. 
        # Better: TTA implementation to return logits sum? No, averaging prob is better.
        # Let's simple calculate IoU manually here on probs.
        
        pred_mask = (avg_pred > 0.5).float()
        
        dims = (2, 3)
        intersection = torch.sum(pred_mask * true_mask, dim=dims)
        union = torch.sum(pred_mask, dim=dims) + torch.sum(true_mask, dim=dims) - intersection
        iou = (intersection + 1e-7) / (union + 1e-7)
        
        running_iou += iou.item()
        
    final_iou = running_iou / len(val_dataset)
    print(f"\nFinal TTA IoU: {final_iou:.4f}")

if __name__ == "__main__":
    model_file = os.path.join(Config.MODELS_DIR, "best_model.pth")
    if not os.path.exists(model_file):
        model_file = os.path.join(Config.MODELS_DIR, "last_model.pth")
        
    run_tta_validation(model_file)
