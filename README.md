# WeedsGalore U-Net: Crop and Weed Segmentation

**A U-Net, trained from scratch, that labels every pixel of a farm image as soil, crop or weed, and a test of whether invisible light helps.**

This project compares two identical U-Net models on the WeedsGalore dataset. One sees standard RGB images. The other also sees red-edge and near-infrared (NIR) bands, which the human eye can't see. Everything else is the same: network design, training settings, data splits and random seed.

Course project for EE8223 Deep Learning at Toronto Metropolitan University. Author: Pal Patel. Full write-up: [report.pdf](report.pdf).

## Results

Test set of 26 images (official WeedsGalore split):

| Class | RGB IoU | Five-band IoU |
|---|---|---|
| Background (soil) | 0.972 | **0.984** |
| Crop | 0.551 | **0.684** |
| Weed | 0.605 | **0.748** |
| **Mean IoU** | 0.710 | **0.805** |
| Weed precision | 0.700 | **0.841** |
| Weed recall | 0.818 | **0.870** |

Adding red-edge and NIR improved mean IoU on **all 26** test images.

<p align="center"><img src="assets/per_image_iou.png" alt="Per-image IoU: five-band vs RGB, every point above the diagonal" width="560"></p>
<p align="center"><sub>Each dot is one test image. Every dot above the dashed line means the five-band model did better than RGB.</sub></p>

## The main challenge: class imbalance

Crops and weeds make up **under 7%** of the pixels. A model can score well by predicting "soil" everywhere and still be useless. To prevent that:

- **Weighted cross-entropy.** Each class is weighted by the inverse square root of how often it appears in the training pixels, so rare crop and weed pixels count more.
- **Plus Dice loss** (weight 0.5) on crop and weed, which directly rewards overlap with the true mask.
- **Model selection by validation mean IoU**, not accuracy, so the saved model is the one that best finds crops and weeds.

## How it works

1. **Data.** Loads the official train, validation and test splits (104 / 26 / 26 images, 600×600 pixels) across all four capture dates. The notebook checks that no image appears twice or in more than one split.
2. **Augmentation.** Random flips and 90° rotations, with the same change applied to each image and its mask.
3. **Model.** A three-stage U-Net: the encoder uses 32, 64 and 128 filters, the bottleneck uses 256, and the decoder joins each level with the matching encoder map. The output is three scores per pixel.
4. **Training.** Adam, batch size 2, up to 100 epochs. The learning rate starts at 0.001 and halves when validation mean IoU stalls for 3 epochs (down to 0.00001). Training stops after 10 epochs without improvement.
5. **Reproducibility.** The seed is fixed (42), and each run saves its settings, per-epoch history, best model and test metrics.

## How it compares

The WeedsGalore paper reports three-class test mean IoU for larger, pretrained models. This small U-Net, trained from scratch, lands between them with five bands:

| Model | RGB | Five-band |
|---|---|---|
| DeepLabv3+ (WeedsGalore paper) | 79.33% | 82.90% |
| MaskFormer (WeedsGalore paper) | 79.26% | 80.27% |
| **U-Net (this project)** | 70.96% | **80.50%** |

The paper's models used pretrained ResNet-50 backbones and a batch size of 8, so the training setups differ and these scores can't say which network is better.

## Limitations

- Each model was trained once, with one seed. More runs would show how much the results vary.
- Red-edge and NIR were added together, so their separate contributions are unknown.
- All images come from one field. Other fields and crops weren't tested.

## Run it

Open `WeedSegmentation.ipynb` in Google Colab with a GPU runtime.

1. Download the WeedsGalore dataset and put it in your Google Drive.
2. Check the Drive paths in Section 2 of the notebook.
3. To view the saved models' results, leave `RUN_RGB` and `RUN_FIVE_BAND` set to `False` and run all cells.
4. To retrain, set the switch to `True` and give the run a new name, so saved results aren't overwritten.

## Tools

Python · TensorFlow/Keras · NumPy · pandas · Matplotlib · Google Colab

## Files

| File | What it is |
|---|---|
| `WeedSegmentation.ipynb` | Data loading, U-Net, training and evaluation |
| `report.pdf` | Final project report |
| `keras_dice_runs/rgb_weighted_dice_seed42/` | RGB run: settings, history, test metrics, per-image metrics, best model |
| `keras_dice_runs/five_band_weighted_dice_seed42/` | Five-band run: the same files |
