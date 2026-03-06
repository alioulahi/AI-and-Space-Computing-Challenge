# Ingenuity Cup Track 3: AI and Space Computing Challenge

## Project Structure
- `data/`: Place your dataset here.
    - `raw/`: unzip your data here.
- `src/`: Source code for the project.
    - `config.py`: Configuration settings (paths, hyperparameters).
    - `dataset.py`: Data loading logic.
    - `model.py`: U-Net model definition.
    - `train.py`: Script to train the model.
    - `inference.py`: Script to generate predictions and submission zip.
    - `prepare_data.py`: Script to process raw masks into binary format.
- `models/`: Where trained models are saved.

## Quick Start Guide

### 1. Setup
Install the required libraries:
```bash
pip install -r requirements.txt
```

### 2. Data Preparation
1.  Download the dataset.
2.  Place the unzipped data into `data/raw`.
3.  Run the preparation script to convert masks to binary (Built-up vs Background):
    ```bash
    python src/prepare_data.py
    ```
    *(Note: You may need to adjust the paths in `src/prepare_data.py` depending on the exact folder name of the downloaded dataset)*.

### 3. Training
Run the training script:
```bash
python src/train.py
```
This will:
- Load the processed data.
- Train the U-Net model.
- Save the best model to `models/best_model.pth`.

### 4. Inference & Submission
To generate predictions for the test set and create a submission zip:
```bash
python src/inference.py
```
Outputs will be saved in `submissions/`.
