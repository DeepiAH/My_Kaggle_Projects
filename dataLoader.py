"""Load and show the image data."""

import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import models, layers  # type: ignore

from config import Config


class DataLoader:
    """Loads image data and shows samples."""

    def __init__(self, config=None):
        self.config = config or Config()
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None

    def load_all(self):
        """Load train, validation, and test datasets."""
        c = self.config

        self.train_ds = tf.keras.utils.image_dataset_from_directory(
            c.TRAIN_FOLDER,
            image_size=(c.IMG_HEIGHT, c.IMG_WIDTH),
            batch_size=c.BATCH_SIZE
        )
        self.val_ds = tf.keras.utils.image_dataset_from_directory(
            c.VAL_FOLDER,
            image_size=(c.IMG_HEIGHT, c.IMG_WIDTH),
            batch_size=c.BATCH_SIZE
        )
        self.test_ds = tf.keras.utils.image_dataset_from_directory(
            c.TEST_FOLDER,
            image_size=(c.IMG_HEIGHT, c.IMG_WIDTH),
            batch_size=c.BATCH_SIZE
        )
        return self.train_ds, self.val_ds, self.test_ds

    def show_sample_images(self):
        """Show 5 sample images from training data."""
        plt.figure(figsize=(10, 10))
        for images, labels in self.train_ds.take(1):
            for i in range(5):
                plt.subplot(3, 3, i + 1)
                plt.imshow(images[i].numpy().astype("uint8"))
                plt.title(int(labels[i]))
                plt.axis("off")
        plt.show()

    @staticmethod
    def get_augmentation():
        """Return data augmentation layers."""
        return models.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ])
