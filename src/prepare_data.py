import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split
from config import Config

def prepare_data():
    print("Preparing data...")
    
    # Define paths
    train_dir = os.path.join(Config.RAW_DATA_DIR, "Train")
    label_dir = os.path.join(train_dir, "GID-label")
    img_dirs = [os.path.join(train_dir, str(i)) for i in range(1, 5)]
    
    # Collect all image paths
    image_paths = []
    for d in img_dirs:
        if os.path.exists(d):
            files = glob.glob(os.path.join(d, "*.jpg"))
            image_paths.extend(files)
    
    print(f"Found {len(image_paths)} images.")
    
    # Create DataFrame
    data = []
    for img_path in image_paths:
        img_name = os.path.basename(img_path)
        mask_name = img_name.replace(".jpg", ".png")
        mask_path = os.path.join(label_dir, mask_name)
        
        if os.path.exists(mask_path):
            data.append({
                "image_path": os.path.abspath(img_path),
                "mask_path": os.path.abspath(mask_path)
            })
    
    df = pd.DataFrame(data)
    print(f"Verified {len(df)} pairs.")
    
    # Split
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
    
    # Save
    os.makedirs(Config.PROCESSED_DATA_DIR, exist_ok=True)
    train_csv = os.path.join(Config.PROCESSED_DATA_DIR, "train.csv")
    val_csv = os.path.join(Config.PROCESSED_DATA_DIR, "val.csv")
    
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    
    print(f"Saved {len(train_df)} training samples to {train_csv}")
    print(f"Saved {len(val_df)} validation samples to {val_csv}")

if __name__ == "__main__":
    prepare_data()
