import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np
import rasterio
from config import Config

class SatelliteDataset(Dataset):
    def __init__(self, image_paths, mask_paths=None, transform=None, preprocessing=None, class_mapping=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.preprocessing = preprocessing
        self.class_mapping = class_mapping

    def __getitem__(self, i):
        # Load image
        image_path = self.image_paths[i]
        
        # Determine if we use rasterio (for tif) or cv2 (for png/jpg)
        if image_path.endswith('.tif') or image_path.endswith('.tiff'):
            with rasterio.open(image_path) as src:
                image = src.read() # (C, H, W)
                image = np.moveaxis(image, 0, -1) # (H, W, C)
        else:
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load mask if available
        mask = None
        if self.mask_paths is not None:
            mask_path = self.mask_paths[i]
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            # Map mask values to class indices
            if self.class_mapping:
                 new_mask = np.zeros_like(mask)
                 for k, v in self.class_mapping.items():
                     new_mask[mask == k] = v
                 mask = new_mask
            else:
                 # Default binary: 76 is built-up (1), others (0)
                 mask = np.where(mask == 76, 1, 0).astype(np.float32)

        # Apply preprocessing
        # Preprocessing (e.g. normalization) should happen before augmentation or as part of it?
        # Usually: Load -> Augment (pixel/spatial) -> Preprocess (Normalize) -> Tensor
        # Converting raw pixel values should happen here.
        
        if self.preprocessing:
            if mask is not None:
                sample = self.preprocessing(image=image, mask=mask)
                image, mask = sample['image'], sample['mask']
            else:
                sample = self.preprocessing(image=image)
                image = sample['image']
        else:
            # Pass image as is (uint8) if no specific preprocessing is defined here.
            # Albumentations Normalize will handle converting to float and normalizing.
            pass

        if self.transform:
            if mask is not None:
                transformed = self.transform(image=image, mask=mask)
                image = transformed['image']
                mask = transformed['mask']
            else:
                image = self.transform(image=image)['image']


        # Ensure mask is a tensor with appropriate shape (H, W) or (C, H, W) -> usually (H, W) for CrossEntropy
        # If binary, it might need to be (1, H, W) for BCEWithLogits
        if mask is not None:
             if isinstance(mask, np.ndarray):
                mask = torch.from_numpy(mask)
             if mask.ndim == 2:
                mask = mask.unsqueeze(0) # (1, H, W) for binary

        return {'image': torch.from_numpy(image) if isinstance(image, np.ndarray) else image, 'mask': mask if mask is not None else None}

    def __len__(self):
        return len(self.image_paths)
