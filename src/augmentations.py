import albumentations as A
from albumentations.pytorch import ToTensorV2
from config import Config

def get_train_transforms():
    """
    Returns the training transformations.
    """
    return A.Compose([
        A.Resize(Config.IMAGE_SIZE, Config.IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Transpose(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.2, rotate_limit=45, p=0.5),
        # improved Augmentations for Phase 2
        A.CoarseDropout(max_holes=8, max_height=32, max_width=32, min_holes=1, min_height=1, min_width=1, fill_value=0, p=0.3),
        A.GridDistortion(p=0.3),
        A.RandomBrightnessContrast(p=0.5),
        A.HueSaturationValue(p=0.2),
        A.Normalize(
            mean=[0.485, 0.456, 0.406], # ImageNet mean
            std=[0.229, 0.224, 0.225],  # ImageNet std
            max_pixel_value=255.0,
            p=1.0
        ),
        ToTensorV2(),
    ])

def get_val_transforms():
    """
    Returns the validation transformations.
    """
    return A.Compose([
        A.Resize(Config.IMAGE_SIZE, Config.IMAGE_SIZE),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
            p=1.0
        ),
        ToTensorV2(),
    ])
