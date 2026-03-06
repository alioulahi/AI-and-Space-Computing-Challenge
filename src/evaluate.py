import os
import torch
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader

from config import Config
from dataset import SatelliteDataset
from augmentations import get_val_transforms
from model import get_model
from utils import DiceLoss, IoUScore

def evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    # Load Validation Data
    val_csv = os.path.join(Config.PROCESSED_DATA_DIR, "val.csv")
    if not os.path.exists(val_csv):
        print("Validation CSV not found!")
        return

    val_df = pd.read_csv(val_csv)
    dataset = SatelliteDataset(
        image_paths=val_df['image_path'].values,
        mask_paths=val_df['mask_path'].values,
        transform=get_val_transforms()
    )
    dataloader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    
    # Load Model
    model_path = os.path.join(Config.MODELS_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return
        
    print(f"Loading model from {model_path}...")
    model = get_model(encoder_name="resnet34", classes=1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Metrics
    iou_fn = IoUScore(threshold=0.5)
    dice_fn = DiceLoss() # This computes 1 - Dice
    
    total_iou = 0.0
    total_dice = 0.0
    count = 0
    
    print("Running evaluation...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            outputs = model(images)
            
            # IoU
            iou = iou_fn(outputs, masks)
            total_iou += iou.item()
            
            # Dice Score (Convert from loss back to score: 1 - loss)
            # Or better, just compute Dice Score directly
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            
            eps = 1e-7
            intersection = (preds * masks).sum()
            union = preds.sum() + masks.sum()
            dice = (2. * intersection + eps) / (union + eps)
            total_dice += dice.item()
            
            count += 1
            
    avg_iou = total_iou / count
    avg_dice = total_dice / count
    
    print("\n" + "="*30)
    print(f"Evaluation Results:")
    print(f"Mean IoU:  {avg_iou:.4f}")
    print(f"Dice Score: {avg_dice:.4f}")
    print("="*30)

if __name__ == "__main__":
    evaluate()
