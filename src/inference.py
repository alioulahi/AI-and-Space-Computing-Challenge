import os
import torch
import cv2
import glob
import numpy as np
from tqdm import tqdm
from PIL import Image

from config import Config
from model import get_model
from augmentations import get_val_transforms

def predict(model, image_path, transform, device):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Preprocess
    augmented = transform(image=image)
    image_tensor = augmented['image'].unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(image_tensor)
        prob = torch.sigmoid(output)
        mask = (prob > 0.5).float()
    
    mask = mask.squeeze().cpu().numpy()
    return mask

def run_inference(source_dir, output_dir, model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    # Load Model
    model = get_model(encoder_name="resnet34", classes=1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Transforms
    transform = get_val_transforms()
    
    # Images - check for both JPG and PNG
    image_paths = glob.glob(os.path.join(source_dir, "*.jpg"))
    if not image_paths:
        image_paths = glob.glob(os.path.join(source_dir, "*.png"))
    # Also check recursive or specific structure if needed
    if not image_paths:
        # Try recursive search if flat structure failed
        image_paths = glob.glob(os.path.join(source_dir, "**", "*.jpg"), recursive=True)
    if not image_paths:
        image_paths = glob.glob(os.path.join(source_dir, "**", "*.png"), recursive=True)
    
    print(f"Found {len(image_paths)} images in {source_dir}")
    os.makedirs(output_dir, exist_ok=True)
    
    for img_path in tqdm(image_paths, desc="Inference"):
        mask = predict(model, img_path, transform, device)
        
        # Save Mask
        # We need to map back to original values if required (e.g. 76 for built-up)
        # For now, saving as 0/255 binary mask
        mask_uint8 = (mask * 255).astype(np.uint8)
        
        # Maintain filename - handle both jpg and png input
        filename = os.path.basename(img_path)
        base_name = os.path.splitext(filename)[0]
        output_filename = base_name + ".png"
        save_path = os.path.join(output_dir, output_filename)
        
        cv2.imwrite(save_path, mask_uint8)

if __name__ == "__main__":
    # Example usage:
    # python src/inference.py --source data/raw/Test --output data/predictions --ckpt models/best_model.pth
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, required=True, help="Directory containing images")
    parser.add_argument('--output', type=str, required=True, help="Directory to save masks")
    parser.add_argument('--ckpt', type=str, default=os.path.join(Config.MODELS_DIR, "best_model.pth"), help="Path to model checkpoint")
    
    args = parser.parse_args()
    
    run_inference(args.source, args.output, args.ckpt)
