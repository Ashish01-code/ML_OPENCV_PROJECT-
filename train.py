import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# -----------------------
# Settings
# -----------------------
data_dir = "D:/DATA_SET"
batch_size = 16
num_epochs = 5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# Image transforms
# -----------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------
# Load datasets
# -----------------------
train_dataset = datasets.ImageFolder(data_dir + "/train", transform=transform)
valid_dataset = datasets.ImageFolder(data_dir + "/valid", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size)

class_names = train_dataset.classes
print("Classes:", class_names)

# -----------------------
# Load pretrained ResNet18
# -----------------------
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Replace final layer
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model = model.to(device)

# -----------------------
# Loss and optimizer
# -----------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -----------------------
# Training loop
# -----------------------
for epoch in range(num_epochs):
    model.train()
    running_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss:.4f}")

# -----------------------
# Save trained model
# -----------------------
torch.save(model.state_dict(), "skin_model.pth")
print("MODEL TRAINED AND SAVED")