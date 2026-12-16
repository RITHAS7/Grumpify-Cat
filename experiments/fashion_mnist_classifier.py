import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data"

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

full_train_dataset = datasets.FashionMNIST(
    root=DATA_ROOT,
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.FashionMNIST(
    root=DATA_ROOT,
    train=False,
    download=True,
    transform=transform
)

train_dataset, val_dataset = random_split(
    full_train_dataset,
    [55000, 5000],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=0
)

# print(f"Training samples: {len(train_dataset)}")
# print(f"Validation samples: {len(val_dataset)}")
# print(f"Test samples: {len(test_dataset)}")

# print(f"image batch shape: {next(iter(train_loader))[0].shape}")
# print(f"label batch shape: {next(iter(train_loader))[1].shape}")

# print(f"image data type: {next(iter(train_loader))[0].dtype}")
# print(f"label data type: {next(iter(train_loader))[1].dtype}")


def visualize_samples(data_loader, num_samples=10):
    data_iter = iter(data_loader)
    for i in range(num_samples):
        images, labels = next(data_iter)
        plt.subplot(2, 5, i + 1)
        plt.imshow(images[0].squeeze(), cmap='gray')
        plt.title(f'Label: {labels[0]}')
        plt.axis('off')
    plt.show()

# visualize_samples(train_loader)

class CNNClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=128 * 7 * 7, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# model = CNNClassifier()
# num_params = sum(
#     p.numel()
#     for p in model.parameters()
#     if p.requires_grad
# )

# print(f"Number of trainable parameters: {num_params}")

# x = torch.randn(8, 1, 28, 28)

# model = CNNClassifier()

# output = model(x)
# assert output.shape == (8, 10)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = CNNClassifier().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 5

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device
):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        output = model(images)

        loss = criterion(output, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_correct += (output.argmax(dim=1) == labels).sum().item()
        total_samples += images.size(0)

    epoch_loss = total_loss / total_samples
    epoch_accuracy = total_correct / total_samples

    return epoch_loss, epoch_accuracy

def evaluate(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            output = model(images)
            loss = criterion(output, labels)
            total_loss += loss.item() * images.size(0)
            total_correct += (output.argmax(dim=1) == labels).sum().item()
            total_samples += images.size(0)

    return (
        total_loss / total_samples,
        total_correct / total_samples
    )

history = {
    "train_loss": [],
    "val_loss": [],
    "train_acc": [],
    "val_acc": []
}

best_val_acc = -1.0

checkpoint_dir = ROOT / "checkpoints"
checkpoint_dir.mkdir(parents=True, exist_ok=True)

checkpoint_path = checkpoint_dir / "fashion_cnn.pth"

for epoch in range(epochs):

    train_loss, train_acc = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
        device
    )

    val_loss, val_acc = evaluate(
        model,
        val_loader,
        criterion,
        device
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Train Loss: {train_loss:.4f}, "
        f"Train Accuracy: {train_acc:.4f}, "
        f"Val Loss: {val_loss:.4f}, "
        f"Val Accuracy: {val_acc:.4f}"
    )

    if val_acc > best_val_acc:

        best_val_acc = val_acc

        torch.save(
            model.state_dict(),
            checkpoint_path
        )

plot_dir = ROOT / "outputs" / "lesson13"
plot_dir.mkdir(parents=True, exist_ok=True)
epoch_numbers = range(1, epochs + 1)

plt.figure()
plt.plot(epoch_numbers, history["train_loss"], label="Training Loss")
plt.plot(epoch_numbers, history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.xticks(list(epoch_numbers))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(plot_dir / "loss.png")
plt.close()

plt.figure()
plt.plot(epoch_numbers, history["train_acc"], label="Training Accuracy")
plt.plot(epoch_numbers, history["val_acc"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.xticks(list(epoch_numbers))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(plot_dir / "accuracy.png")
plt.close()



model.load_state_dict(
    torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )
)

test_loss, test_acc = evaluate(
    model,
    test_loader,
    criterion,
    device
)

print(f"Test accuracy: {test_acc * 100:.2f}%")

class_names = test_dataset.classes
all_labels = []
all_predictions = []
misclassified_images = []
misclassified_labels = []
misclassified_predictions = []
misclassified_probabilities = []

model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)
        predicted_probabilities, predictions = probabilities.max(dim=1)

        all_labels.extend(labels.tolist())
        all_predictions.extend(predictions.cpu().tolist())

        incorrect = predictions.cpu() != labels
        if incorrect.any():
            misclassified_images.extend(images.cpu()[incorrect])
            misclassified_labels.extend(labels[incorrect].tolist())
            misclassified_predictions.extend(predictions.cpu()[incorrect].tolist())
            misclassified_probabilities.extend(
                predicted_probabilities.cpu()[incorrect].tolist()
            )

matrix = confusion_matrix(all_labels, all_predictions, labels=range(10))
matrix_display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=class_names
)
fig, ax = plt.subplots(figsize=(10, 10))
matrix_display.plot(ax=ax, xticks_rotation="vertical", colorbar=False)
ax.set_title("Fashion-MNIST Confusion Matrix")
fig.tight_layout()
fig.savefig(plot_dir / "confusion_matrix.png")
plt.close(fig)

# print("\nClassification report:")
# print(classification_report(
#     all_labels,
#     all_predictions,
#     labels=range(10),
#     target_names=class_names,
#     zero_division=0
# ))

# print("Incorrect predictions (actual, predicted, predicted-class probability):")
# for actual, predicted, probability in zip(
#     misclassified_labels,
#     misclassified_predictions,
#     misclassified_probabilities
# ):
#     print(
#         f"Actual: {class_names[actual]}, Predicted: {class_names[predicted]}, "
#         f"Probability: {probability:.4f}"
#     )

num_to_plot = min(12, len(misclassified_images))
if num_to_plot:
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for index, ax in enumerate(axes.flat):
        if index < num_to_plot:
            image = misclassified_images[index].squeeze()
            image = image * 0.5 + 0.5  # Undo normalization for display.
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            ax.set_title(
                f"Actual: {class_names[misclassified_labels[index]]}\n"
                f"Pred: {class_names[misclassified_predictions[index]]} "
                f"({misclassified_probabilities[index]:.2f})",
                fontsize=9
            )
        ax.axis("off")
    fig.suptitle("Incorrectly Classified Test Images")
    fig.tight_layout()
    fig.savefig(plot_dir / "misclassified_images.png")
    plt.close(fig)

def predict_image(model, image, device):

    model.eval()

    image = image.unsqueeze(0).to(device)

    with torch.no_grad():

        logits = model(image)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        confidence, predicted_class = (
            probabilities.max(dim=1)
        )

    return (
        predicted_class.item(),
        confidence.item()
    )

image, actual_label = test_dataset[0]

predicted_class, confidence = predict_image(
    model,
    image,
    device
)

print(
    f"Predicted class: {class_names[predicted_class]}, "
    f"Confidence: {confidence:.4f}, "
    f"Actual class: {class_names[actual_label]}"
)
