"""Grad-CAM: See where the model is looking."""

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


class GradCAM:
    """Generates heatmaps showing where the model focuses."""

    def __init__(self, model, last_conv_layer_name='conv2d_2'):
        self.model = model
        self.last_conv_layer_name = last_conv_layer_name

        # Build the model so all layers know their shapes
        # Use the image size from the model (150x150x3)
        self.model.build(input_shape=(None, 150, 150, 3))

    def make_heatmap(self, img_array):
        """Create a heatmap for a single image."""
        # Use GradientTape to watch intermediate outputs
        images = tf.cast(img_array, tf.float32)

        with tf.GradientTape() as tape:
            # Manually pass through each layer
            x = images
            conv_output = None

            for layer in self.model.layers:
                # Build nested sequential layers if needed
                if not layer.built:
                    layer.build(x.shape)
                x = layer(x, training=False)

                if layer.name == self.last_conv_layer_name:
                    conv_output = x
                    tape.watch(conv_output)

            # x is the final sigmoid prediction
            loss = x[:, 0]

        # Get gradients of prediction w.r.t. conv layer output
        grads = tape.gradient(loss, conv_output)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Build heatmap
        conv_output = conv_output[0]
        heatmap = conv_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

        return heatmap.numpy()

    def show(self, test_ds):
        """Show original X-ray next to Grad-CAM overlay."""
        for images, labels in test_ds.take(1):
            img = images[0:1]
            heatmap = self.make_heatmap(img)

            # Resize heatmap to match image size
            heatmap_resized = tf.image.resize(
                heatmap[..., tf.newaxis],
                [images.shape[1], images.shape[2]]
            ).numpy().squeeze()

            plt.figure(figsize=(10, 4))

            plt.subplot(1, 2, 1)
            plt.imshow(images[0].numpy().astype("uint8"))
            plt.title("Original X-ray")
            plt.axis("off")

            plt.subplot(1, 2, 2)
            plt.imshow(images[0].numpy().astype("uint8"))
            plt.imshow(heatmap_resized, alpha=0.4, cmap='jet')
            plt.title("Where model looks")
            plt.axis("off")

            plt.show()
            break
