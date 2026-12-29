"""
Transfer learning: what a frozen ImageNet backbone is worth.

Practice project. Fashion-MNIST, 4,000 training images, 2,000 test images,
three ways to classify them:

  A) raw pixels + logistic regression          (the honest baseline)
  B) frozen ResNet18 features + logistic regression  (transfer learning)
  C) a small CNN trained from scratch on the same 4,000 images

Then a data-efficiency curve: how each approach behaves with 500, 1,000,
2,000 and 4,000 training images. That curve is the real argument for
pretrained features - they matter most when labels are scarce.

Run:  python transfer.py
"""

import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

SEED = 42
TRAIN_N = 4000
TEST_N = 2000
BATCH = 128
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

torch.manual_seed(SEED)
np.random.seed(SEED)


def load_subset(train=True, n=1000):
    # PIL images from the dataset; convert once to tensors here
    ds = torchvision.datasets.FashionMNIST(root="./data", train=train, download=True)
    to_tensor = transforms.ToTensor()
    images = torch.stack([to_tensor(ds[i][0]) for i in range(n)])  # (n, 1, 28, 28) in [0,1]
    labels = torch.tensor([ds[i][1] for i in range(n)])
    return images, labels


def pixel_matrix(images):
    """28x28 grayscale, flattened and scaled to [0, 1]."""
    return images.float().view(len(images), -1).numpy()


def backbone_features(images, model, batch=BATCH):
    """Frozen ImageNet ResNet18 penultimate features (512-d)."""
    # Inputs are already tensors of shape (1, 28, 28) in [0, 1], so the
    # channel repeat is done with a tensor op rather than Grayscale(3).
    resize = transforms.Resize(64)
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def prep(img):
        return normalize(resize(img.repeat(3, 1, 1)))
    feats = []
    with torch.no_grad():
        for start in range(0, len(images), batch):
            chunk = torch.stack([prep(img) for img in images[start:start + batch]])
            feats.append(model(chunk))
    return torch.cat(feats).numpy()


class SmallCNN(nn.Module):
    """Two conv blocks trained from scratch - deliberately modest."""

    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def train_cnn(train_images, train_labels, epochs=5):
    model = SmallCNN()
    x = train_images.float()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    start = time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x))
        total = 0.0
        for i in range(0, len(x), BATCH):
            idx = perm[i:i + BATCH]
            optimizer.zero_grad()
            loss = criterion(model(x[idx]), train_labels[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        print(f"    epoch {epoch + 1}/{epochs}  loss {total / len(x):.4f}")
    return model, time.time() - start


def score(model, images, labels):
    model.eval()
    x = images.float()
    preds = []
    with torch.no_grad():
        for start in range(0, len(x), BATCH):
            preds.append(model(x[start:start + BATCH]).argmax(dim=1))
    return accuracy_score(labels.numpy(), torch.cat(preds).numpy())


def main():
    print(f"Loading Fashion-MNIST: {TRAIN_N} train / {TEST_N} test")
    train_images, train_labels = load_subset(train=True, n=TRAIN_N)
    test_images, test_labels = load_subset(train=False, n=TEST_N)
    y_train, y_test = train_labels.numpy(), test_labels.numpy()

    print("\nExtracting features...")
    t0 = time.time()
    X_train_px = pixel_matrix(train_images)
    X_test_px = pixel_matrix(test_images)
    pixel_time = time.time() - t0

    backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
    backbone.fc = nn.Identity()
    backbone.eval()
    t0 = time.time()
    X_train_ft = backbone_features(train_images, backbone)
    X_test_ft = backbone_features(test_images, backbone)
    feature_time = time.time() - t0
    print(f"  pixels: {X_train_px.shape[1]}-d in {pixel_time:.1f}s  |  "
          f"backbone: {X_train_ft.shape[1]}-d in {feature_time:.1f}s")

    # --- A) raw pixels ---
    t0 = time.time()
    clf_px = LogisticRegression(max_iter=2000, n_jobs=-1).fit(X_train_px, y_train)
    acc_px = accuracy_score(y_test, clf_px.predict(X_test_px))
    px_time = time.time() - t0

    # --- B) frozen backbone features ---
    t0 = time.time()
    clf_ft = LogisticRegression(max_iter=2000, n_jobs=-1).fit(X_train_ft, y_train)
    acc_ft = accuracy_score(y_test, clf_ft.predict(X_test_ft))
    ft_time = time.time() - t0

    # --- C) small CNN from scratch ---
    print("\n  Training the small CNN from scratch:")
    cnn, cnn_time = train_cnn(train_images, train_labels, epochs=5)
    acc_cnn = score(cnn, test_images, test_labels)

    print(f"\n{'Approach':34s} {'Features':>9s} {'Test acc':>9s} {'Fit time':>9s}")
    print(f"{'A) raw pixels + logistic':34s} {X_train_px.shape[1]:9d} {acc_px:9.4f} {px_time:8.1f}s")
    print(f"{'B) frozen ResNet18 + logistic':34s} {X_train_ft.shape[1]:9d} {acc_ft:9.4f} {ft_time:8.1f}s")
    print(f"{'C) small CNN from scratch':34s} {'-':>9s} {acc_cnn:9.4f} {cnn_time:8.1f}s")

    # --- data-efficiency curve ---
    print(f"\nData efficiency (logistic regression, same test set):")
    print(f"{'Train images':>13s} {'pixels':>9s} {'backbone':>9s} {'gap':>8s}")
    for n in (500, 1000, 2000, 4000):
        a_px = accuracy_score(y_test, LogisticRegression(max_iter=2000, n_jobs=-1)
                              .fit(X_train_px[:n], y_train[:n]).predict(X_test_px))
        a_ft = accuracy_score(y_test, LogisticRegression(max_iter=2000, n_jobs=-1)
                              .fit(X_train_ft[:n], y_train[:n]).predict(X_test_ft))
        print(f"{n:13d} {a_px:9.4f} {a_ft:9.4f} {a_ft - a_px:+8.4f}")


if __name__ == "__main__":
    main()
