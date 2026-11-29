# pip install torch torchvision medmnist scikit-learn

Yksinkertaisin ja nopein tapa tehdä X-ray Lungs Pneumonia Classifier -esimerkki on käyttää MedMNIST-paketin PneumoniaMNIST-aineistoa (valmiit 28×28-kokoiset keuhkoröntgenkuvat, 0 = normaali, 1 = keuhkokuume) ja pientä PyTorch-CNN-mallia, joka pyörii sekunneissa vaikka omalla koneella.

Miksi tämä on hyvä lähtökohta?
Ei manuaalista tiedostohallintaa: medmnist lataa ja pilkkoo valmiiksi train-, val- ja test-joukot.
Nopea iteroida: Pieni kuvakoko ja kevyt malli antavat palautteen nopeasti, jolloin voit keskittyä metrikoiden, kynnysarvon (0.5 vs. korkeampi Recall) ja ennusteiden tarkasteluun.
Helppo kasvattaa: Kun perusputki toimii, voit vaihtaa SimpleXrayCNN-mallin tilalle esimerkiksi ResNet18- tai DenseNet121-mallin ja käyttää korkeampiresoluutioisempaa kuvadataa.

Tässä ovat viralliset linkit edellisen esimerkin **MedMNIST / PneumoniaMNIST** -datasettiin:

* **Projektin verkkosivusto ja yleiskuvaus:** [MedMNIST (medmnist.com)](https://medmnist.com/)
* **Virallinen jakelulinkki (Zenodo – MedMNIST+, sisältää koot 28×28, 64×64, 128×128 ja 224×224):** [Zenodo: MedMNIST+ Dataset](https://zenodo.org/records/10519652)
* **Lähdekoodi ja Python-kirjaston dokumentaatio:** [GitHub: MedMNIST/MedMNIST](https://github.com/MedMNIST/MedMNIST)

**Huomio:** Kun ajat koodiesimerkin komennon `DataClass(split="train", download=True)`, Python-kirjasto lataa `pneumoniamnist.npz`-tiedoston automaattisesti Zenodosta ilman, että sinun tarvitsee ladata sitä käsin selaimella. Jos haluat ladata tiedoston suoraan manuaalisesti (esim. ilman PyTorchia), löydät `pneumoniamnist.npz`-paketin (noin 4,2 Mt perusversiossa) suoraan yllä olevasta Zenodo-linkistä.