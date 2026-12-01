# ML in Medical Imaging

A minimal, fast pneumonia classifier for chest X-rays. Uses the PneumoniaMNIST dataset from MedMNIST (28×28 images, `0` = normal, `1` = pneumonia) and a small PyTorch CNN that trains in 1–2 minutes on a laptop. The script downloads the data, trains for 5 epochs, prints test metrics and shows plots (confusion matrix, ROC, threshold trade-off, example predictions, Grad-CAM). Medical image classification is a core deep-learning application. A CNN learns hierarchical features from pixels. The same ideas scale from this tiny model to real radiology systems. Understanding metrics beyond accuracy (ROC-AUC, recall, precision, threshold choice) and visualising what the model attends to (Grad-CAM) are essential skills. Chest X-ray pneumonia classifier on PneumoniaMNIST (28x28 images). Trains a small CNN for a few epochs, evaluates it on the test split and produces diagnostic plots (confusion matrix, ROC curve, threshold trade-off,
example predictions and Grad-CAM heatmaps).

<div align="center">
  <img src="figures/confusion_roc.png" alt="Confusion matrix and ROC" width="50%">
  <br>
  <sub>Figure 1: Confusion matrix and ROC curve. Almost all pneumonia cases are found, but specificity is lower.</sub>
</div>

---

## Dataset and Model

PneumoniaMNIST is derived from a public pediatric chest X-ray dataset (Kermany et al. 2018, Guangzhou Women and Children’s Medical Center): frontal chest X-rays of children aged 1–5.

- Binary task: normal vs pneumonia  
- ~5 900 images (train ~4 700, val ~520, test 624)  
- Imbalanced (pneumonia ~74 % of train, ~62 % of test)  
- Resized to 28×28 → fine detail is lost  

Links: [medmnist.com](https://medmnist.com/), [Zenodo](https://zenodo.org/records/10519652), [GitHub](https://github.com/MedMNIST/MedMNIST), Yang et al. (2023). Scientific Data. ([Nature](https://www.nature.com/articles/s41597-022-01721-8)).

Instructions: `DataClass(split="train", download=True)` downloads `pneumoniamnist.npz` (~4.2 MB) automatically. Manual download from the Zenodo link is also possible.

Model: Two conv blocks (`Conv2d → ReLU → MaxPool`, 16 → 32 channels) + one linear layer (single logit). Trained with `BCEWithLogitsLoss` + Adam (lr 1e-3), batch size 64, 5 epochs. Default decision threshold = 0.5.

## Results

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

| Metric        | Value | Note                                      |
|---------------|-------|-------------------------------------------|
| Accuracy      | 0.840 | “Always pneumonia” baseline ≈ 0.625       |
| ROC-AUC       | 0.930 | Threshold-independent class separation    |
| Recall        | 0.987 | 385 / 390 pneumonia cases found           |
| Precision     | 0.802 | ≈ 1 in 5 positives is a false alarm       |

MedMNIST v2 reports ≈ AUC 0.94–0.95 and accuracy 0.85 for ResNet-18/50 at 28×28. This tiny CNN is competitive.

## Figures

<div align="center"> <img src="figures/threshold_tradeoff.png" alt="Threshold trade-off" width="50%"> <br> <sub>Figure 2: Threshold trade-off. Raising the threshold from 0.5 → ≈ 0.9 improves precision (~0.80 → ~0.89) while recall drops (~0.99 → ~0.92).</sub> </div> <div align="center"> <img src="figures/random_samples.png" alt="Random samples" width="50%"> <br> <sub>Figure 3: Random test samples with true and predicted labels.</sub> </div> <div align="center"> <img src="figures/misclassified.png" alt="Misclassified" width="50%"> <br> <sub>Figure 4: Misclassified test images. All shown errors are normal images predicted as pneumonia (often with high confidence). At 28×28 many are hard even for a human eye.</sub> </div> <div align="center"> <img src="figures/grad_cam.png" alt="Grad-CAM" width="50%"> <br> <sub>Figure 5: Grad-CAM mostly highlights central/lower chest. Treat heatmaps from such a small model with caution.</sub> </div>

## Notes

Validation AUC (≈ 0.99) is higher than test AUC (≈ 0.93) → distribution shift; validation can be optimistic.  

In medicine recall is more important than accuracy: missing pneumonia is worse than a false alarm.  

Threshold 0.5 affects accuracy (not AUC) and is rarely optimal. Tune it on the validation set.  

Results vary between runs (accuracy ~0.84–0.87). Report mean over several seeds.  

Not for clinical use — teaching example on small single-hospital images.

Threshold (0.5) affects accuracy, not AUC, and should be tuned on validation data. Unlike ROC-AUC, accuracy depends on the decision threshold, and `0.5` is not optimal when class distributions differ across train, validation, and test splits (as well as when val AUC of ~0.99 is higher than test AUC of ~0.93). Choose the threshold on the validation set, not on the test set.

## Running
 
```
pip install torch torchvision medmnist scikit-learn matplotlib
python xray_pneumonia_classifier.py
```
 
## Docker
 
Docker packages the whole environment (Python, PyTorch, MedMNIST, scikit-learn, etc.) into a single container image. Anyone who runs the image gets exactly the same environment you have, without installing anything on their own machine.

Impact on the code: none. The Python script stays unchanged. Docker only adds a few files that describe how to build and run the container:
 
- `Dockerfile` – instructions for what goes into the image
- `requirements.txt` – list of Python packages
- `docker-compose.yml` – service definition (build, volumes, environment, command)

Build and run with Docker Compose
 
Run all commands in the folder that contains the `Dockerfile` and `docker-compose.yml`.
 
1. Open a terminal in the project folder.
   `cd /path/to/project`  
   *Check:* `ls Dockerfile docker-compose.yml` lists both files without errors.
2. Build the image (first run, or whenever dependencies change).  
   `docker compose build`  
   *Check:* the command finishes without errors and creates the image for the `ml-imaging` service.
3. Start the container and run the script.
   `docker compose up`  
   *Check:* the script’s logs are printed to the terminal, and any saved output files appear in the `./outputs` folder.
> If `docker compose up` fails with a YAML error, check the indentation of the `volumes` and `environment` lists and the `command` line in `docker-compose.yml`.
 
Plain Docker (without Compose)
 
```
docker build -t ml-medical-imaging .
docker run --rm -it ml-medical-imaging
```
 
## Spark
 
Apache Spark is a tool for processing large amounts of data in a distributed way (across several machines or CPU cores). It is excellent for cleaning, filtering and transforming data at scale.
 
Impact on the current project: very little. The dataset here is tiny (~5 900 images at 28×28), so Spark would add complexity without any real benefit. It would be like using a truck to empty a sandbox.
 
Spark becomes useful when:
 
- you move to larger DICOM/NIfTI datasets,
- you need heavy preprocessing (e.g. hundreds of thousands of images),
- you want to distribute data loading and preprocessing.
In such a setup Spark would only handle data preparation, while model training would stay in PyTorch (`xray_pneumonia_classifier.py`).
  
In one sentence: Docker makes the project easy to run anywhere, with no code changes; Spark is for big-data processing and is overkill for this small project.
 
## Project
 
```
ML-in-Medical-Imaging/
├── figures/                          # Plots used in this README
├── xray_pneumonia_classifier.py      # Everything (data, model, train, eval, plots)
├── requirements.txt                  # Python dependencies
├── Dockerfile                        # Container image definition
├── docker-compose.yml                # Build and run configuration
└── README.md
```
