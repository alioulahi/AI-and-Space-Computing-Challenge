import os

class Config:
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # src/
    ROOT_DIR = os.path.dirname(BASE_DIR) # project root
    DATA_DIR = os.path.join(ROOT_DIR, 'data')
    RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
    MODELS_DIR = os.path.join(ROOT_DIR, 'models')
    SUBMISSION_DIR = os.path.join(ROOT_DIR, 'submissions')

    # Data
    IMAGE_SIZE = 512 # Fixed GID resolution
    CHANNELS = 3 # RGB
    NUM_CLASSES = 1 # Built-up vs Background

    # Training
    BATCH_SIZE = 4
    LEARNING_RATE = 1e-4
    EPOCHS = 100
    NUM_WORKERS = 0  # For DataLoader
    SEED = 42
    DEVICE = 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu'

    # Model
    ENCODER = 'efficientnet-b4'
    ENCODER_WEIGHTS = 'imagenet'
