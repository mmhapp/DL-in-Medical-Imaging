# X-ray Lungs Pneumonia Classifier

A minimal, fast pneumonia classifier for chest X-rays. It uses the **PneumoniaMNIST** dataset from the MedMNIST package (28×28 images, `0` = normal, `1` = pneumonia) and a small PyTorch CNN that trains in a minute or two on a laptop.

---

## Quick start

```bash
pip install torch torchvision medmnist scikit-learn matplotlib
python xray_pneumonia_classifier.py
```

The script downloads the data, trains for 5 epochs, prints test metrics and shows plots: confusion matrix, ROC curve, threshold trade-off, example predictions and Grad-CAM heatmaps.

## Why this is a good starting point

- **No manual data handling:** `medmnist` downloads the data and provides train/val/test splits.
- **Fast feedback:** small images and a tiny model let you focus on metrics, thresholds and error analysis.
- **Easy to scale up:** swap `SimpleXrayCNN` for ResNet18/DenseNet121 and use larger images (`size=128` or `224`).

## Dataset

PneumoniaMNIST is based on a public pediatric chest X-ray dataset (Kermany et al. 2018, Guangzhou Women and Children's Medical Center): frontal chest X-rays of children aged 1–5.

- Binary task: normal vs. pneumonia
- ~5,900 images: train ~4,700, val ~520, test 624
- Imbalanced: pneumonia is ~74 % of train and ~62 % of test
- Resized to 28×28, so fine detail is lost

Links:

- Project site: [medmnist.com](https://medmnist.com/)
- Data (Zenodo, MedMNIST+, sizes 28/64/128/224): [zenodo.org/records/10519652](https://zenodo.org/records/10519652)
- Code and docs: [github.com/MedMNIST/MedMNIST](https://github.com/MedMNIST/MedMNIST)

`DataClass(split="train", download=True)` fetches `pneumoniamnist.npz` (~4.2 MB) automatically, so no manual download is needed.

## Model

Two conv blocks (`Conv2d → ReLU → MaxPool`, 16 and 32 channels) and one linear layer with a single logit. Trained with `BCEWithLogitsLoss` and Adam (lr 1e-3), batch size 64, 5 epochs, decision threshold 0.5.

## Results

Example run:

```
Epoch 1/5 - train loss: 0.4269 - val AUC: 0.9741
Epoch 2/5 - train loss: 0.1679 - val AUC: 0.9830
Epoch 3/5 - train loss: 0.1395 - val AUC: 0.9871
Epoch 4/5 - train loss: 0.1237 - val AUC: 0.9892
Epoch 5/5 - train loss: 0.1102 - val AUC: 0.9896
Test accuracy:  0.8397
Test ROC-AUC:   0.9296
Test recall:    0.9872
Test precision: 0.8021
```

| Metric | Value | Comment |
|---|---|---|
| Test accuracy | 0.840 | Naive "always pneumonia" baseline is ~0.625 |
| Test ROC-AUC | 0.930 | Good class separation, independent of threshold |
| Recall | 0.987 | 385 of 390 pneumonia cases found |
| Precision | 0.802 | About 1 in 5 positive predictions is a false alarm |

Reference: the MedMNIST v2 paper reports roughly AUC 0.94–0.95 and accuracy 0.85 for ResNet-18/50 at 28×28 (check the paper for exact numbers). This tiny CNN is in the same range.

## Figures

![Confusion matrix and ROC curve](figures/confusion_roc.png)

The model catches almost every pneumonia case (5 missed) but labels 95 of 234 normal images as pneumonia, so specificity is only ~0.59.

![Threshold trade-off](figures/threshold_tradeoff.png)

Raising the threshold from 0.5 to about 0.9 lifts precision from ~0.80 to ~0.89 while recall drops from ~0.99 to ~0.92. Pick the threshold on the validation set, not the test set.

![Random test images](figures/random_samples.png)
![Misclassified images](figures/misclassified.png)

All shown errors are normal images predicted as pneumonia, often with high confidence. At 28×28 many of them are hard to tell apart even by eye.

![Grad-CAM](figures/grad_cam.png)

Grad-CAM highlights mostly the central and lower chest rather than the lung fields themselves. Treat heatmaps from such a small model with caution: they show what drives the prediction, not necessarily clinically meaningful features.

## Notes

1. **Validation AUC (0.99) is higher than test AUC (0.93).** The splits differ in distribution, so validation scores can be optimistic.
2. **Recall matters most in medicine.** A missed pneumonia is worse than a false alarm. Report recall and precision, not only accuracy.
3. **Results vary between runs.** Test accuracy has ranged from ~0.84 to ~0.87. Run several seeds and report the mean.
4. **Not for clinical use.** This is a teaching example on small images from a single hospital.

## Ideas for improvement

- Use `size=128` or `224` (and update the `Linear` input size).
- Add class weighting: `BCEWithLogitsLoss(pos_weight=...)`.
- Add augmentation (small rotations, brightness changes).
- Select the best epoch and threshold on the validation set.
- Switch to a pretrained ResNet18.

## Files

| File | Description |
|---|---|
| `xray_pneumonia_classifier.py` | Data loading, model, training, evaluation, plots |
| `figures/` | Result plots used in this README |
| `README.md` | This file |

1. Manual download note (Dataset-osioon)
DataClass(split="train", download=True) fetches pneumoniamnist.npz (~4.2 MB) automatically, so no manual download is needed. If you prefer to download the file manually (e.g., without PyTorch), you can get it directly from the Zenodo link above.

2. Frontal chest X-rays (Dataset-osioon)
PneumoniaMNIST is based on a public pediatric chest X-ray dataset (Kermany et al. 2018, Guangzhou Women and Children's Medical Center): frontal chest X-rays of children aged 1–5.

3. **Threshold (0.5) affects accuracy, not AUC, and should be tuned on validation data.** Unlike ROC-AUC, accuracy depends on the decision threshold, and `0.5` is not optimal when class distributions differ across train, validation, and test splits (as well as when val AUC of ~0.99 is higher than test AUC of ~0.93). Choose the threshold on the validation set, not on the test set.