from config import Config
from dataLoader import DataLoader
from modelBuilding import ModelBuilder
from trainer import Trainer
from evaluator import Evaluator
from gradCam import GradCAM


def main():
    # Step 1: Load data
    print("Loading data...")
    config = Config()
    loader = DataLoader(config)
    train_ds, val_ds, test_ds = loader.load_all()

    # Step 2: Show some sample images
    loader.show_sample_images()

    # Step 3: Build the model
    print("Building model...")
    builder = ModelBuilder()
    model = builder.build()
    builder.summary()

    # Step 4: Train the model
    print("Training...")
    trainer = Trainer(model, config)
    trainer.train(train_ds, val_ds)
    trainer.plot_results()

    # Step 5: Evaluate on test data
    print("Evaluating...")
    evaluator = Evaluator(model)
    evaluator.evaluate(test_ds)
    evaluator.get_predictions(test_ds)
    evaluator.print_metrics()

   # Step 6: Grad-CAM
    cam = GradCAM(model, last_conv_layer_name='conv2d_2')
    cam.show(test_ds)


if __name__ == '__main__':
    main()