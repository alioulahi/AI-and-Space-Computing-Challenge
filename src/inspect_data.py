import os
import cv2
import numpy as np
from glob import glob

TRAIN_DIR = "data/raw/Train"
LABEL_DIR = os.path.join(TRAIN_DIR, "GID-label")
IMG_DIRS = [os.path.join(TRAIN_DIR, str(i)) for i in range(1, 5)]

def inspect_data():
    print("Inspecting Masks...")
    mask_files = glob(os.path.join(LABEL_DIR, "*.png"))
    if not mask_files:
        print("No mask files found!")
        return

    # Check first 5 masks
    for i, m_path in enumerate(mask_files[:5]):
        mask = cv2.imread(m_path, cv2.IMREAD_GRAYSCALE) # Masks are usually grayscale
        if mask is None: # Might be RGB even if mask
             mask = cv2.imread(m_path, cv2.IMREAD_UNCHANGED)
        
        print(f"Mask: {os.path.basename(m_path)}")
        print(f"  Shape: {mask.shape}")
        print(f"  Unique values: {np.unique(mask)}")
        print("-" * 20)

    print("\nInspecting Images and Pairing...")
    total_images = 0
    found_masks = 0
    
    for img_dir in IMG_DIRS:
        if not os.path.exists(img_dir):
            print(f"Directory not found: {img_dir}")
            continue
            
        img_files = glob(os.path.join(img_dir, "*.jpg"))
        count = len(img_files)
        total_images += count
        print(f"Directory {os.path.basename(img_dir)}: {count} images")
        
        # Check pairing for a few
        paired = 0
        for img_path in img_files:
            img_name = os.path.basename(img_path)
            mask_name = img_name.replace(".jpg", ".png")
            mask_path = os.path.join(LABEL_DIR, mask_name)
            if os.path.exists(mask_path):
                paired += 1
        
        print(f"  Paired masks found: {paired}/{count}")
        found_masks += paired

        if img_files:
             # Inspect one image
             img = cv2.imread(img_files[0])
             print(f"  Sample Image Shape: {img.shape}")

    print(f"\nTotal Images: {total_images}")
    print(f"Total Paired Masks: {found_masks}")

if __name__ == "__main__":
    inspect_data()
