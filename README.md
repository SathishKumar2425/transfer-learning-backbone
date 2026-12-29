# Transfer Learning: What a Frozen Backbone Is Worth

A pretrained ImageNet model applied to Fashion-MNIST, measured against the two things it has to beat: raw pixels and a small CNN trained from scratch.

The honest result: the frozen backbone wins, but by 1.5 points - and the reason it is not more is worth understanding.

## Setup

- **Data:** Fashion-MNIST - 4,000 training images, 2,000 test images, 10 clothing classes (downloaded on first run, ~30 MB)
- **A) Raw pixels** - 784 dimensions, scaled to [0, 1], logistic regression
- **B) Frozen backbone** - ImageNet ResNet18, classification head removed, 512-dimensional penultimate features, logistic regression on top
- **C) Small CNN** - two conv blocks trained from scratch on the same 4,000 images, 5 epochs

## Results (real run, seed 42)

| Approach | Features | Test accuracy | Time |
|---|---|---|---|
| A) raw pixels + logistic regression | 784 | 0.8145 | 1.4 s fit |
| **B) frozen ResNet18 + logistic regression** | **512** | **0.8295** | 11.0 s extract + 1.7 s fit |
| C) small CNN from scratch (5 epochs) | — | 0.8125 | 5.7 s |

### The gain is real but modest

+1.5 points over raw pixels, and +1.7 over the from-scratch CNN. Both are smaller than the numbers transfer learning is usually sold on, and the reason is the domain gap: ImageNet features are trained on colour photographs of objects; Fashion-MNIST is 28x28 grayscale clothing silhouettes. The backbone's early filters still transfer (edges, textures), but its high-level features are less relevant.

The 512 backbone features also beat 784 raw pixels with *fewer* dimensions - the useful part is not the size, it is what the features encode.

### Data efficiency is where transfer earns its place

| Training images | Pixels | Frozen backbone | Gap |
|---|---|---|---|
| 500 | 0.7885 | 0.8105 | **+0.0220** |
| 1,000 | 0.7955 | 0.8225 | **+0.0270** |
| 2,000 | 0.8150 | 0.8290 | +0.0140 |
| 4,000 | 0.8145 | 0.8295 | +0.0150 |

The advantage is largest with the fewest labels (+2.7 points at 1,000 images) and shrinks as data grows. That is the real argument for pretrained features: they buy you accuracy you would otherwise have to pay for in labelled data. The pixel baseline also flattens out between 2,000 and 4,000 images, while the backbone keeps a small edge - the linear model on raw pixels has hit its ceiling.

### The from-scratch CNN needed more than a fair run

At 3 epochs it scored 0.7805; at 5 epochs, 0.8125. It is still climbing when training stops, which means the comparison flatters transfer learning slightly - a properly trained CNN on this data would likely land near or above the frozen features. That is the honest caveat: this repo does not show that from-scratch training cannot work, it shows that pretrained features are competitive almost immediately, with no training loop at all.

## Why freeze the backbone at all

1. **No training loop to tune.** Feature extraction is one pass, then a logistic regression - a few seconds and no learning rate, epochs or augmentation choices.
2. **Works on tiny datasets.** With 500 labels the backbone is clearly better, which is the common situation in a real project.
3. **A strong baseline for fine-tuning.** Before spending GPU hours on fine-tuning, this gives a number to beat.

## Run it

```bash
pip install -r requirements.txt
python transfer.py
```

About 30 seconds on CPU, plus a one-time ~30 MB dataset download and ~45 MB of pretrained weights.

## Repo structure

```
transfer.py       # feature extraction, three approaches, data-efficiency curve
STUDY_NOTES.md    # interview questions to answer about this code
requirements.txt
```

The dataset and the pretrained weights are downloaded on first run, not committed.

## Honest limitations

- **Subset, not the full dataset.** 4,000 of 60,000 training images keeps this runnable on CPU. On the full set, a from-scratch CNN closes much of the gap.
- **Domain mismatch.** ImageNet features on grayscale 28x28 clothing are not the ideal pairing; a domain-matched pretrained model (or in-domain self-supervised features) would do better.
- **The CNN was under-trained.** 5 epochs is not convergence, and it had no augmentation, batch norm or learning-rate schedule.
- **Frozen only.** No fine-tuning comparison, which is usually the next step and often worth several points.
- **One split, one seed.** Differences of 1-2 points need repeated runs before they can be called reliably different.
