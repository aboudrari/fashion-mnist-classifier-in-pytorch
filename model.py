"""
Fashion-MNIST Classifier in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_fashion_mnist
def load_fashion_mnist(n_train=10000, n_test=2000):

    base_url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"

    filenames = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz"
    ]

    # Download files if they don't already exist
    file_paths = {}

    for filename in filenames:

        file_path = os.path.join(tempfile.gettempdir(), filename)

        if not os.path.exists(file_path):
            urllib.request.urlretrieve(base_url + filename, file_path)

        file_paths[filename] = file_path

    # Read and parse training images
    with gzip.open(file_paths["train-images-idx3-ubyte.gz"], "rb") as f:
        X_train = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
        X_train = X_train.reshape(-1, 28, 28)

    # Read and parse training labels
    with gzip.open(file_paths["train-labels-idx1-ubyte.gz"], "rb") as f:
        y_train = np.frombuffer(f.read(), dtype=np.uint8, offset=8)

    # Read and parse test images
    with gzip.open(file_paths["t10k-images-idx3-ubyte.gz"], "rb") as f:
        X_test = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
        X_test = X_test.reshape(-1, 28, 28)

    # Read and parse test labels
    with gzip.open(file_paths["t10k-labels-idx1-ubyte.gz"], "rb") as f:
        y_test = np.frombuffer(f.read(), dtype=np.uint8, offset=8)

    # Select requested number of samples
    X_train = X_train[:n_train]
    y_train = y_train[:n_train]

    X_test = X_test[:n_test]
    y_test = y_test[:n_test]

    # Convert NumPy arrays to PyTorch tensors
    X_train = torch.tensor(X_train, dtype=torch.float32) / 255.0
    y_train = torch.tensor(y_train, dtype=torch.int64)

    X_test = torch.tensor(X_test, dtype=torch.float32) / 255.0
    y_test = torch.tensor(y_test, dtype=torch.int64)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test
    }

# Step 2 - FashionDataset
class FashionDataset(Dataset):
    def __init__(self, X, y, mean=0.2860, std=0.3530):
        # TODO: store X, y, mean, std
        super().__init__()
        self.X = X
        self.y = y
        self.mean = mean
        self.std = std

    def __len__(self):
        # TODO
        return len(self.X)

    def __getitem__(self, i):
        # TODO: ((X[i] - mean) / std, y[i])
        return (((self.X[i] - self.mean) / self.std), self.y[i])

# Step 3 - make_loaders
def make_loaders(data, batch_size=64, val_size=2000, seed=42):

    #Split training data into train and validation
    X_train = data["X_train"][:-val_size]
    y_train = data["y_train"][:-val_size]

    X_val = data["X_train"][-val_size:]
    y_val = data["y_train"][-val_size:]

    # Create Dataset objects
    train_ds = FashionDataset(X_train, y_train)
    val_ds = FashionDataset(X_val, y_val)
    test_ds = FashionDataset(data["X_test"], data["y_test"])

    # Create a seeded generator
    g = torch.Generator().manual_seed(seed)

    # Create DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=g
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False
    )

    # Store dataset sizes
    sizes = (len(train_ds), len(val_ds), len(test_ds))

    # Return everything in a dictionary
    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "sizes": sizes
    }

# Step 4 - MLP
class MLP(nn.Module):
    def __init__(self, hidden1=300, hidden2=100, n_classes=10):
        super().__init__()

        self.fc1 = nn.Linear(784, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.out = nn.Linear(hidden2, n_classes)

    def forward(self, x):
        x = x.flatten(start_dim=1)

        x = nn.ReLU()(self.fc1(x))
        x = nn.ReLU()(self.fc2(x))

        x = self.out(x)

        return x


def count_parameters(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

# Step 5 - train_one_epoch
def train_one_epoch(model, loader, loss_fn, optimizer):
    # TODO: model.train(); per batch: zero_grad, forward, loss, backward, step; return mean batch loss.
    # train mode 
    model.train()
    total = 0 
    for xb, yb in loader:
        optimizer.zero_grad()
        # calculat loss 
        loss = loss_fn(model(xb), yb)
        # backward 
        loss.backward()
        # optimization 
        optimizer.step()

        total += loss.item()

    return total / len(loader)

# Step 6 - evaluate
def evaluate(model, loader, loss_fn):
    # TODO: eval mode + no_grad; return (mean loss over examples, accuracy) as floats.
    # eval mode
    model.eval()
    # sotre the total loss
    total_loss = 0
    # correct ones 
    correct = 0
    n = 0
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            total_loss += loss_fn(logits, yb).item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
    return total_loss / n , correct / n

# Step 7 - fit
import copy
import torch
import torch.nn as nn

def fit(model, loaders, epochs=5, lr=0.05, seed=42):

    # Set random seed
    torch.manual_seed(seed)

    # Define loss function and optimizer
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr= lr)

    # Initialize history
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": []
    }

    # Track the best model
    best_acc = -1
    best_epoch = 0
    best_state = None

    # Training loop
    for epoch in range(epochs):

        # Train for one epoch
        train_loss = train_one_epoch(model, loaders["train"], loss_fn, optimizer)

        # Evaluate on validation data
        val_loss, val_acc = evaluate(model, loaders['val'], loss_fn)

        # Record metrics
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # Check whether this is the best epoch
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
    # Restore the best model weights
    model.load_state_dict(best_state)

    # Add best epoch to history
    history["best_epoch"] = best_epoch

    return history

# Step 8 - lr_range_test
import torch
import torch.nn as nn

def lr_range_test(make_model, loader, lrs, n_batches=20, seed=42):

    loss_fn = nn.CrossEntropyLoss()
    results = {}

    for lr in lrs:
        torch.manual_seed(seed)
        model = make_model()
        opt = torch.optim.SGD(model.parameters(), lr=lr)

        losses = []
        for i, (X, y) in enumerate(loader):
            if i == n_batches:
                break
            opt.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        results[lr] = sum(losses) / len(losses)

    return results

# Step 9 - random_search
import numpy as np
import torch

def random_search(loaders, n_trials=4, epochs=2, seed=42):
    rng = np.random.default_rng(seed)
    trials = []

    for _ in range(n_trials):
        hidden1 = int(rng.choice([100, 200, 300]))
        hidden2 = int(rng.choice([50, 100]))
        lr = float(rng.choice([0.01, 0.05, 0.1]))

        torch.manual_seed(seed)
        model = MLP(hidden1, hidden2)
        history = fit(model, loaders, epochs, lr, seed)

        trials.append({
            "hidden1": hidden1,
            "hidden2": hidden2,
            "lr": lr,
            "val_acc": max(history["val_acc"]),
        })

    best = max(trials, key=lambda t: t["val_acc"])
    return {"trials": trials, "best": best}

# Step 10 - test_accuracy
import torch.nn as nn

def test_accuracy(model, loaders):
    loss, acc = evaluate(model, loaders["test"], nn.CrossEntropyLoss())
    return acc

# Step 11 - save_model
import torch

def save_model(model, path):
    torch.save({
        "state_dict": model.state_dict(),
        "config": {
            "hidden1": model.fc1.out_features,
            "hidden2": model.fc2.out_features,
            "n_classes": model.out.out_features,
        },
    }, path)

def load_model(path):
    ckpt = torch.load(path)
    model = MLP(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model

# Step 12 - predict_classes
import torch

CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

def predict_classes(model, images):
    x = torch.tensor(images, dtype=torch.float32) / 255
    x = (x - 0.2860) / 0.3530
    model.eval()
    with torch.no_grad():
        logits = model(x)
    return [CLASS_NAMES[i] for i in logits.argmax(1).tolist()]

