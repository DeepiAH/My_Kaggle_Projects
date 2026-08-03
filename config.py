"""Settings for the project."""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


class Config:
    """All project settings in one place."""

    # Folder paths
    TRAIN_FOLDER = 'C:/kaggle/archive/chest_xray/train'
    VAL_FOLDER = 'C:/kaggle/archive/chest_xray/val'
    TEST_FOLDER = 'C:/kaggle/archive/chest_xray/test'

    # Image size
    IMG_HEIGHT = 150
    IMG_WIDTH = 150

    # Training settings
    BATCH_SIZE = 32
    EPOCHS = 10
    CLASS_WEIGHT = {0: 1.0, 1: 0.35}  # Normal:Pneumonia ratio ~1:3
