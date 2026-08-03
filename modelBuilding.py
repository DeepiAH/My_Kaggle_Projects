"""Build the CNN model."""

from tensorflow.keras import models, layers  # type: ignore

from dataLoader import DataLoader


class ModelBuilder:
    """Builds and compiles the CNN model."""

    def __init__(self):
        self.model = None

    def build(self):
        """Create a simple CNN for classifying X-ray images."""
        data_augmentation = DataLoader.get_augmentation()

        self.model = models.Sequential([
            data_augmentation,
            layers.Rescaling(1./255),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')
        ])

        self.model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        return self.model

    def summary(self):
        """Print model summary."""
        self.model.summary()
