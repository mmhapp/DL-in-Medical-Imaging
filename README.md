# ML in Medical Imaging

A minimal, fast pneumonia classifier for chest X-rays. Uses the PneumoniaMNIST dataset from MedMNIST (28×28 images, `0` = normal, `1` = pneumonia) and a small PyTorch CNN that trains in 1–2 minutes on a laptop. The script downloads the data, trains for 5 epochs, prints test metrics and shows plots (confusion matrix, ROC, threshold trade-off, example predictions, Grad-CAM). Medical image classification is a core deep-learning application. A CNN learns hierarchical features from pixels. The same ideas scale from this tiny model to real radiology systems. Understanding metrics beyond accuracy (ROC-AUC, recall, precision, threshold choice) and visualising what the model attends to (Grad-CAM) are essential skills.

<div align="center">
  <img src="confusion_roc.png" alt="Confusion matrix and ROC" width="70%">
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

![Threshold trade-off](threshold_tradeoff.png)  
Raising the threshold from 0.5 → ≈ 0.9 improves precision (~0.80 → ~0.89) while recall drops (~0.99 → ~0.92).

![Random samples](random_samples.png)  
![Misclassified](misclassified.png)  
All shown errors are normal images predicted as pneumonia (often with high confidence). At 28×28 many are hard even for a human eye.

![Grad-CAM](grad_cam.png)  
Grad-CAM mostly highlights central/lower chest. Treat heatmaps from such a small model with caution.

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

```
docker build -t ml-medical-imaging .
docker run --rm -it ml-medical-imaging
# docker-compose up
```

## Project

```
├── figures/                          # Plots used in this README
├── xray_pneumonia_classifier.py      # Everything (data, model, train, eval, plots)
└── README.md
```


---


Chest X-ray pneumonia classifier on PneumoniaMNIST (28x28 images).

Trains a small CNN for a few epochs, evaluates it on the test split and
produces diagnostic plots (confusion matrix, ROC curve, threshold trade-off,
example predictions and Grad-CAM heatmaps).

Docker-kontti rakennetaan ja käynnistetään docker compose -komennoilla samassa kansiossa, jossa Dockerfile ja docker-compose.yml sijaitsevat. Huomaa, että docker-compose.yml-tiedostossasi on muutama pieni sisennys- ja rakenneseikka (volumes- ja environment-listojen sisennys sekä command-rivi), jotka kannattaa korjata ennen ajoa.

Avaa terminaali projektikansioon
Edistyksen tarkistus
Siirry kansioon, jossa Dockerfile ja docker-compose.yml ovat (cd /polku/projektiin).
Verification: Komento ls Dockerfile docker-compose.yml listaa molemmat tiedostot ilman virhettä.

Rakenna Docker-image
Kerta-ajo tai riippuvuuksien muuttuessa
Suorita docker compose build.
Verification: Komento päättyy ilman virheitä ja luo ml-imaging-palvelun imagen.

Käynnistä kontti ja aja skripti
Ajo
Suorita docker compose up.
Verification: Terminaaliin tulostuu xray.py-skriptin lokit ja ./outputs-kansioon ilmestyy mahdolliset tallennetut tulostiedostot.


Nykyinen projekti on yksi tiedosto (`xray.py`) + README + muutama kuva. Se tekee kaiken itse: lataa datan, kouluttaa pienen CNN:n ja piirtää kuvat.

### Docker – “laatikko” jossa koodi ajaa

**Mitä se tekee?**  
Docker paketoi koko ympäristön (Python, torch, medmnist, scikit-learn jne.) yhteen “laatikkoon”. Kun joku ajaa `docker run`, hän saa **tasan saman ympäristön** kuin sinulla, ilman että tarvitsee asentaa mitään koneelleen.

**Miten se vaikuttaa nykyiseen koodiin?**  
- Koodiin itseensä **ei tarvitse muuttaa mitään**.  
- Vain lisäät kaksi tiedostoa:
  - `Dockerfile` (ohjeet siitä, mitä laatikkoon laitetaan)
  - `requirements.txt` (lista paketeista)

**Uusi projektirakenne:**
```
ML-in-Medical-Imaging/
├── xray.py                 ← sama kuin ennen
├── requirements.txt        ← uusi
├── Dockerfile              ← uusi
├── README.md
└── (kuvat)
```

### Spark – datan käsittelijä isommalle mittakaavalle

**Mitä se tekee?**  
Spark on työkalu, joka osaa käsitellä **isoja datamääriä** hajautetusti (usealla koneella tai usealla ytimellä). Se on erinomainen datan siivoamiseen, suodattamiseen ja muuntamiseen.

**Miten se vaikuttaa nykyiseen koodiin?**  
Nykyinen koodi on niin pieni (5 900 kuvaa 28×28), että Spark **ei tuo juuri mitään hyötyä**. Se on kuin käyttäisi rekkaa hiekkalaatikon tyhjentämiseen.

Sparkista on hyötyä vasta kun:
- siirryt isompiin DICOM/NIfTI-aineistoihin
- haluat tehdä raskasta esikäsittelyä (esim. satojatuhansia kuvia)
- haluat hajauttaa datan latauksen ja esikäsittelyn

**Miten se asettuisi rakenteeseen?**  
Yleensä Spark hoitaa vain datan valmistelun, ja itse mallin koulutus jää edelleen PyTorchille (`xray.py`).

Esimerkki uudesta rakenteesta:
```
ML-in-Medical-Imaging/
├── xray.py                 ← mallin koulutus (sama kuin ennen)
├── spark_preprocess.py     ← uusi: Spark-koodi datan esikäsittelyyn
├── Dockerfile
├── requirements.txt
└── ...
```

### Yhteenveto yhdellä lauseella

- **Docker** = tekee projektista helposti ajettavan “laatikon”, koodiin ei tarvitse koskea.  
- **Spark** = työkalu ison datan käsittelyyn, mutta nykyiseen pieneen projektiin se on liian raskas ja turha.

Haluatko, että näytän konkreettisesti miten nuo tiedostot (Dockerfile + requirements.txt) kirjoitetaan tähän projektiin?