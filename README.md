# Fruit classifier: does transfer learning work on real phone photos?

CSCI1409 Deep Learning, final project (Option A). Author: Inara Assylzhanova.

**Question.** How much better is a pretrained CNN (ResNet18, fine-tuned) than a small CNN trained from scratch,
when both are trained on studio photos and tested on real photos I took with my phone?

**Task.** Image classification, 5 classes: `apple`, `banana`, `lemon`, `orange`, `tomato`.
**Main metric:** macro-F1 on my own test set.

## Data

| Split | Source | Size |
|---|---|---|
| Train | [Fruits-360](https://github.com/fruits-360) (MIT license), 100×100 studio photos on white background, all varieties of the 5 fruits, balanced per class | 4910 (982 per class) |
| Validation | Fruits-360 `Test` folder (images not used for training), balanced per class | 1650 (330 per class) |
| Test | my own phone photos, `data/test/`, pushed before any training | 152 (apple 30, banana 26, lemon 30, orange 35, tomato 31) |

Train and validation come from Fruits-360, test comes only from my phone, so the test set cannot overlap
with them (the notebook also checks for identical files across splits). Validation is from the same
studio domain as training, so it is used only to pick the best epoch; it does not show how well the model
works on real photos — only the test set does.

Excluded photos and the reason for each are listed in `data/excluded/excluded.csv`.

Photos were processed with `prepare_photos.py`: rotation fixed, resized to 1024 px on the long side,
EXIF metadata removed (no GPS or phone data in the repository). Originals with metadata are kept locally.

Source: Mihai Oltean, *Fruits-360 dataset*, 2017–. https://github.com/fruits-360

## Labeling rules

- One photo = one class. Every photo shows only one kind of fruit; several pieces of the same fruit are allowed.
- The label is the kind of fruit, not the variety: green, red and yellow apples are all `apple`;
  cherry tomatoes are `tomato`; green lemons are `lemon`.
- Cut or peeled fruit keeps the label of the fruit, if it is still recognisable to me.
- **Unclear cases (excluded from val/test):**
  - two or more kinds of fruit clearly visible in the frame;
  - mandarins / tangerines (not an orange);
  - photos so blurry or dark that I cannot tell the fruit myself;
  - near-identical shots of the same scene (only one is kept).
- Photos with several kinds of fruit are kept separately in `extra/` (not used for metrics),
  only to show what the model does outside its task.

Examples:
- clear case: [apple_001](data/test/apple/apple_001.jpg)
- green apple is still `apple`: [apple_011](data/test/apple/apple_011.jpg)
- one tomato on a pile of cherry tomatoes is `tomato` (all fruit in the frame are tomatoes): [tomato_002](data/test/tomato/tomato_002.jpg)
- dark photo, still recognisable, kept: [lemon_025](data/test/lemon/lemon_025.jpg)
- excluded, two kinds of fruit: [banana_027](extra/banana_027.jpg)

## Experiments

| Run | Model | Pretraining | Augmentation | Seeds |
|---|---|---|---|---|
| baseline | small CNN (4 conv blocks, 390k params) | none | yes | 0, 1, 2 |
| main | ResNet18, all layers fine-tuned | ImageNet | yes | 0, 1, 2 |
| frozen | ResNet18, only the last layer trained | ImageNet | yes | 0 |
| regularization | ResNet18, all layers fine-tuned | ImageNet | **no** | 0 |

Hardware: Google Colab, Tesla T4; versions in `requirements.txt`, `environment.txt`. Seeds fixed with `set_seed`.
Loss: cross-entropy. Optimizer: Adam (lr 1e-3 for the small CNN and the frozen model, 1e-4 for fine-tuning).
8 epochs, batch 64, input 224×224, ImageNet normalization. The checkpoint with the best validation macro-F1 is kept.
The test set is used once, after all runs are finished.

## Results (test set, 152 own photos)

| Model | Seeds | Accuracy | Macro-F1 |
|---|---|---|---|
| small CNN from scratch (baseline) | 3 | 0.263 ± 0.040 | **0.225 ± 0.032** |
| ResNet18 fine-tuned (main) | 3 | 0.660 ± 0.043 | **0.609 ± 0.057** |
| ResNet18 frozen, only last layer trained | 1 | 0.697 | 0.706 |
| ResNet18 fine-tuned, no augmentation | 1 | 0.566 | 0.528 (vs 0.663 with augmentation, same seed 0) |

Mean ± standard deviation over seeds 0, 1, 2. Full numbers: `outputs/test_results.csv`, `outputs/test_summary.csv`.

**Main result.** On real phone photos the pretrained ResNet18 is far better than the CNN from scratch
(macro-F1 0.61 vs 0.23; with 5 balanced classes, guessing gives about 0.2).

**What did not work.**
- Validation did not predict test performance. On Fruits-360 validation the CNN reached macro-F1 0.82–0.86 and
  ResNet18 reached 1.00, but on my photos they got 0.23 and 0.61. Validation comes from the same studio domain
  (white background) as training, so it cannot show the domain shift to real photos.
- Fine-tuning all layers was not better than the frozen feature extractor (0.61 vs 0.71, frozen is one seed only).
  A likely reason: with all layers trainable the network adapts to white-background studio images.

**Regularization test.** Removing augmentation lowered macro-F1 from 0.663 to 0.528 (seed 0),
so augmentation (random crop, rotation, colour jitter) helps on real photos.

**Errors.** The main model (ResNet18 fine-tuned, seed 0) makes 45 errors out of 152. Most errors are bananas
predicted as orange/apple on carpet, plastic bags or wooden crates, and lemons predicted as orange (warm light,
plastic bag). Every error with its cause: `outputs/errors.csv`; examples: `outputs/plots/errors.png`.

| Cause | Errors |
|---|---|
| background (carpet, plastic bag, crates, hand) | 21 |
| look-alike class (lemon ↔ orange) + background / light | 15 |
| light (dark photo) + background | 6 |
| small or cut-off object | 3 |

## Repository

```
data/test/<class>/       my test photos (pushed before training)
data/excluded/           photos removed from the test set (near-duplicates), with reasons
extra/                   photos with several fruits, not used for metrics
fruit_classifier.ipynb   whole pipeline: data, training, evaluation, error analysis, inference demo
prepare_photos.py        resize photos and remove EXIF
recompute_metrics.py     recompute metrics from saved predictions
outputs/
  experiment_log.csv     every run
  history/               loss per epoch for every run
  predictions/           test-set predictions for every run
  test_results.csv, test_summary.csv
  errors.csv             errors of the main model with their causes
  plots/                 loss curves, confusion matrices, errors
requirements.txt, environment.txt
```

## Reproduce

1. Open `fruit_classifier.ipynb` in Google Colab, choose a T4 GPU, run all cells.
2. Recompute any reported number without running a model:
   ```
   python recompute_metrics.py outputs/predictions/resnet18_ft_aug_s0.csv
   ```
3. Inference demo: last cell of the notebook (downloads the weights from the GitHub release).

Trained weights: https://github.com/inarchik005/fruit-classifier/releases/tag/v1
