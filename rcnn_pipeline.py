import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from torch import nn, optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from PIL import Image
import pandas as pd
from tqdm import tqdm

# ====================================================
# Dataset
# ====================================================
class BUSDataset(Dataset):
    def __init__(self, csv_data, img_dir, transform=None):
        if isinstance(csv_data, str):
            self.df = pd.read_csv(csv_data)
        else:
            self.df = csv_data.copy()
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['image'])
        img = Image.open(img_path).convert('RGB')
        label = int(row['label'])
        if self.transform:
            img = self.transform(img)
        return img, label

# ====================================================
# Load CSV and split dataset
# ====================================================
labels_df = pd.read_csv(r"BUS_RCNN\labels.csv")
train_df, test_df = train_test_split(
    labels_df, test_size=0.2, stratify=labels_df['label'], random_state=42
)
img_dir = r"BUS_RCNN\images"

# ====================================================
# Transforms
# ====================================================
train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])
test_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

train_dataset = BUSDataset(train_df, img_dir, train_transform)
test_dataset = BUSDataset(test_df, img_dir, test_transform)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# ====================================================
# Device and Model
# ====================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
num_classes = 3
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# ====================================================
# Loss and Optimizer
# ====================================================
# Optional: add class weights if needed (e.g., to handle Malignant imbalance)
# Example:
# class_weights = torch.tensor([1.0, 1.5, 2.0]).to(device)
# criterion = nn.CrossEntropyLoss(weight=class_weights)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ====================================================
# Training Loop
# ====================================================
num_epochs = 15
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")

# ====================================================
# Evaluation
# ====================================================
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(device)
        outputs = model(imgs)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

print("\nClassification Report:")
print(classification_report(
    all_labels,
    all_preds,
    labels=[0,1,2],
    target_names=["Normal","Benign","Malignant"],
    zero_division=0
))
