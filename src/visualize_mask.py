import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt

# Use absolute path from config or manual
TRAIN_DIR = "data/raw/Train"
LABEL_DIR = os.path.join(TRAIN_DIR, "GID-label")
IMG_DIR = os.path.join(TRAIN_DIR, "1")

# Map values to colors
# 0: Black, 29: Blue, 76: Red (Built-up?), 149: Green (Farmland?)
COLOR_MAP = {
    0: [0, 0, 0],
    29: [0, 0, 255],     # Blue
    76: [255, 0, 0],     # Red
    149: [0, 255, 0],    # Green
}

def visualize_sample():
    print("Visualizing sample...")
    # Find an image with existing mask
    img_files = glob.glob(os.path.join(IMG_DIR, "*.jpg"))
    
    for img_path in img_files[:5]:
        img_name = os.path.basename(img_path)
        mask_name = img_name.replace(".jpg", ".png")
        mask_path = os.path.join(LABEL_DIR, mask_name)
        
        if os.path.exists(mask_path):
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # Create color mask
            h, w = mask.shape
            color_mask = np.zeros((h, w, 3), dtype=np.uint8)
            
            found_values = np.unique(mask)
            print(f"Sample {img_name}: Unique Mask Values: {found_values}")
            
            for v in found_values:
                if v in COLOR_MAP:
                    color_mask[mask == v] = COLOR_MAP[v]
                else:
                    color_mask[mask == v] = [255, 255, 255] # White for unknown
            
            # Overlay
            overlay = cv2.addWeighted(img, 0.7, color_mask, 0.3, 0)
            
            # Save
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            plt.title(f"Image: {img_name}")
            plt.imshow(img)
            plt.subplot(1, 2, 2)
            plt.title(f"Overlay (Red=76, Blue=29, Green=149)")
            plt.imshow(overlay)
            
            out_path = f"vis_{img_name}"
            plt.savefig(out_path)
            print(f"Saved visualization to {out_path}")
            return # Just one sample

if __name__ == "__main__":
    visualize_sample()
