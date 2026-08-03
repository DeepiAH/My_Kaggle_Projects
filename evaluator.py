"""Evaluate the model on test data."""

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


class Evaluator:
    """Evaluates the model and prints metrics."""

    def __init__(self, model):
        self.model = model
        self.y_true = []
        self.y_pred = []
        self.y_pred_classes = []

    def evaluate(self, test_ds):
        """Print test accuracy and loss."""
        test_loss, test_accuracy = self.model.evaluate(test_ds)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")

    def get_predictions(self, test_ds):
        """Get model predictions on test data."""
        self.y_true = []
        self.y_pred = []

        for images, labels in test_ds:
            predictions = self.model.predict(images)
            self.y_true.extend(labels.numpy())
            self.y_pred.extend(predictions.flatten())

        self.y_pred_classes = [1 if p > 0.5 else 0 for p in self.y_pred]

    def print_metrics(self):
        """Print confusion matrix, classification report, and AUC score."""
        # Confusion Matrix
        print("\nConfusion Matrix:")
        print(confusion_matrix(self.y_true, self.y_pred_classes))

        # Classification Report
        print("\nClassification Report:")
        print(classification_report(self.y_true, self.y_pred_classes,
                                    target_names=['Normal', 'Pneumonia']))

        # AUC-ROC
        print(f"AUC-ROC: {roc_auc_score(self.y_true, self.y_pred):.4f}")
