import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import time
import numpy as np

from config import Config
from dataset import SatelliteDataset
from augmentations import get_train_transforms, get_val_transforms
from model import get_model
from utils import DiceLoss, IoUScore # Need to implement these in utils.py

def train_one_epoch(model, optimizer, scheduler, dataloader, device, loss_fn):
    model.train()
    running_loss = 0.0
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        images = batch['image'].to(device, dtype=torch.float32)
        masks = batch['mask'].to(device, dtype=torch.float32)
        
        
        optimizer.zero_grad()
        
        # MixUp Implementation
        if np.random.random() < 0.5: # Apply MixUp 50% of the time
            lam = np.random.beta(1.0, 1.0)
            index = torch.randperm(images.size(0)).to(device)
            
            mixed_images = lam * images + (1 - lam) * images[index, :]
            
            # Forward pass with mixed images
            outputs = model(mixed_images)
            
            # Loss is mix of both targets
            loss = lam * loss_fn(outputs, masks) + (1 - lam) * loss_fn(outputs, masks[index, :])
        else:
            outputs = model(images)
            loss = loss_fn(outputs, masks)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        pbar.set_postfix(loss=loss.item())
        
    if scheduler:
        scheduler.step()
        
    return running_loss / len(dataloader)

def validate(model, dataloader, device, loss_fn, iou_fn):
    model.eval()
    running_loss = 0.0
    running_iou = 0.0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            images = batch['image'].to(device, dtype=torch.float32)
            masks = batch['mask'].to(device, dtype=torch.float32)
            
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            iou = iou_fn(outputs, masks)
            
            running_loss += loss.item()
            running_iou += iou.item()
            
    return running_loss / len(dataloader), running_iou / len(dataloader)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    # Load dataframes
    train_df = pd.read_csv(os.path.join(Config.PROCESSED_DATA_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(Config.PROCESSED_DATA_DIR, "val.csv"))
    
    # Datasets
    # Use binary class mapping if needed, or default logic in dataset.py
    # For now relying on dataset.py default binary logic (76->1)
    train_dataset = SatelliteDataset(
        image_paths=train_df['image_path'].values,
        mask_paths=train_df['mask_path'].values,
        transform=get_train_transforms(),
        preprocessing=None # Albumentations handles normalizations
    )
    
    val_dataset = SatelliteDataset(
        image_paths=val_df['image_path'].values,
        mask_paths=val_df['mask_path'].values,
        transform=get_val_transforms(),
        preprocessing=None
    )
    
    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    
    # Model
    model = get_model(encoder_name="resnet34", classes=1)
    model.to(device)
    
    # Optimizer & Loss
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=1e-4)
    
    # Combined Loss: BCE + Dice
    bce_fn = nn.BCEWithLogitsLoss()
    dice_fn = DiceLoss()
    
    def criterion(outputs, targets):
        return 0.5 * bce_fn(outputs, targets) + 0.5 * dice_fn(outputs, targets)
        
    # IoU Metric
    iou_fn = IoUScore()

    # Scheduler
    # Phase 2: Cosine Annealing with Warm Restarts
    # T_0=10 (first restart at epoch 10), T_mult=2 (next at 10+20=30, then 30+40=70...)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6) 
    
    # Training Loop
    best_loss = float('inf')
    os.makedirs(Config.MODELS_DIR, exist_ok=True)
    
    print("Starting training...")
    for epoch in range(Config.EPOCHS):
        print(f"\nEpoch {epoch+1}/{Config.EPOCHS}")
        
        train_loss = train_one_epoch(model, optimizer, None, train_loader, device, criterion)
        val_loss, val_iou = validate(model, val_loader, device, criterion, iou_fn)
        
        # Step Scheduler (CosineAnnealing usually stepped per epoch or batch. Per epoch here is fine)
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f} | LR: {current_lr:.2e}")
        
        # Save best model
        if val_loss < best_loss:
            best_loss = val_loss
            save_path = os.path.join(Config.MODELS_DIR, "best_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model to {save_path}")
            
        # Save last checkpoint
        torch.save(model.state_dict(), os.path.join(Config.MODELS_DIR, "last_model.pth"))

if __name__ == "__main__":
    main()
