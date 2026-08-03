"""Train the model and plot results."""

import matplotlib.pyplot as plt

from config import Config


class Trainer:
    """Trains the model and plots learning curves."""

    def __init__(self, model, config=None):
        self.model = model
        self.config = config or Config()
        self.history = None

    def train(self, train_ds, val_ds):
        """Train the model."""
        self.history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config.EPOCHS,
            class_weight=self.config.CLASS_WEIGHT
        )
        return self.history

    def plot_results(self):
        """Plot accuracy and loss curves."""
        plt.figure(figsize=(12, 4))

        # Accuracy
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], label='Train')
        plt.plot(self.history.history['val_accuracy'], label='Validation')
        plt.title('Accuracy')
        plt.legend()

        # Loss
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], label='Train')
        plt.plot(self.history.history['val_loss'], label='Validation')
        plt.title('Loss')
        plt.legend()

        plt.show()
