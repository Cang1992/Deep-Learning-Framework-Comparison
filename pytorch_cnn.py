import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# --- Configuration --- #
IMG_HEIGHT = 32
IMG_WIDTH = 32
CHANNELS = 3
NUM_CLASSES = 10
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001

# --- Data Loading and Preprocessing --- #
def load_and_preprocess_data():
    """Loads CIFAR-10 dataset and preprocesses it for PyTorch model."""
    print("Loading CIFAR-10 dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    trainset = torchvision.datasets.CIFAR10(root=".", train=True,
                                            download=True, transform=transform)
    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE,
                                              shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root=".", train=False,
                                           download=True, transform=transform)
    testloader = DataLoader(testset, batch_size=BATCH_SIZE,
                                             shuffle=False, num_workers=2)

    print("Data preprocessing complete.")
    return trainloader, testloader

# --- Model Definition --- #
class CNN(nn.Module):
    """Simple Convolutional Neural Network model for PyTorch."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(CHANNELS, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * (IMG_HEIGHT // 4) * (IMG_WIDTH // 4), 64) # (IMG_HEIGHT // 4) because of two pooling layers
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(64, NUM_CLASSES)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.conv3(x))
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        return x

def create_cnn_model():
    """Instantiates the PyTorch CNN model."""
    model = CNN()
    print("PyTorch CNN model created.")
    print(model)
    return model

# --- Model Training --- #
def train_model(model, trainloader):
    """Trains the given PyTorch model."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("Starting PyTorch model training...")
    for epoch in range(EPOCHS):
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch + 1}, Loss: {running_loss / len(trainloader):.4f}")
    print("PyTorch model training complete.")

# --- Model Evaluation --- #
def evaluate_model(model, testloader):
    """Evaluates the trained PyTorch model on the test dataset."""
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Accuracy of the network on the 10000 test images: {accuracy:.2f}%")

# --- Main Execution Flow --- #
if __name__ == "__main__":
    print("--- PyTorch CNN Example ---")
    trainloader, testloader = load_and_preprocess_data()
    model = create_cnn_model()
    train_model(model, trainloader)
    evaluate_model(model, testloader)
    print("PyTorch CNN example finished.")
