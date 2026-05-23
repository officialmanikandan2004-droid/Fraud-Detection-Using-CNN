import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os
import json
from PIL import Image
import glob

# Paths for saving logs, models, and evaluation results
MODEL_SAVE_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/models/Best_Model90.pth"
ARCHITECTURE_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/archi&optimze/model_architecture.pth"
OPTIMIZER_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/archi&optimze/optimizer_state.pth"
EVAL_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/evaluation result/eval.json"
LOG_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/logs/training_log.txt"

# Dataset paths
TRAIN_REAL_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/preprocessed/train/images/real"
TRAIN_FAKE_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/preprocessed/train/images/fake"
TEST_REAL_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/preprocessed/test/images/real"
TEST_FAKE_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/preprocessed/test/images/fake"

# Image transformations
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

# Custom Dataset Class
class FraudDataset(Dataset):
    def __init__(self, real_path, fake_path, transform=None):
        self.transform = transform
        self.data = []
        self.labels = []
        
        # Load real images (label 0)
        for img_path in glob.glob(os.path.join(real_path, "*.jpg")):
            self.data.append(img_path)
            self.labels.append(0)
        
        # Load fake images (label 1)
        for img_path in glob.glob(os.path.join(fake_path, "*.jpg")):
            self.data.append(img_path)
            self.labels.append(1)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# Define the CNN Model(Enhanced)
class FraudDetectionCNN(nn.Module):
    def __init__(self):
        super(FraudDetectionCNN, self).__init__()
        self.model = resnet50(weights=ResNet50_Weights.DEFAULT)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )
    
    def forward(self, x):
        return self.model(x)

# Function to save model state
def save_checkpoint(model, optimizer, epoch, best_acc):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc
    }
    torch.save(checkpoint, MODEL_SAVE_PATH)
    torch.save(model, ARCHITECTURE_PATH)
    torch.save(optimizer.state_dict(), OPTIMIZER_PATH)
    print("✅ Model checkpoint, architecture, and optimizer state saved!")

# Function to log training progress
def log_training(epoch, train_acc, val_acc, train_loss):
    with open(LOG_PATH, "a") as log_file:
        log_file.write(f"Epoch {epoch}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, Loss: {train_loss:.4f}\n")

# Function to save evaluation metrics
def save_evaluation_metrics(acc, precision, recall, f1):
    eval_metrics = {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
    with open(EVAL_PATH, "w") as f:
        json.dump(eval_metrics, f, indent=4)
    print("📊 Evaluation metrics saved!")

# Function to load model state (Resume training)
def load_checkpoint(model, optimizer):
    if os.path.exists(MODEL_SAVE_PATH):
        checkpoint = torch.load(MODEL_SAVE_PATH)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"✅ Resumed from Epoch {checkpoint['epoch']} with Best Accuracy: {checkpoint['best_acc']:.4f}")
        return checkpoint['epoch'], checkpoint['best_acc']
    return 0, 0.0

# Function to evaluate model
def evaluate_model(model, dataloader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
    
    acc = accuracy_score(y_true, y_pred) * 100
    precision = precision_score(y_true, y_pred, average='macro') * 100
    recall = recall_score(y_true, y_pred, average='macro') * 100
    f1 = f1_score(y_true, y_pred, average='macro') * 100
    print(f"📊 Accuracy: {acc:.2f}%, Precision: {precision:.2f}%, Recall: {recall:.2f}%, F1-score: {f1:.2f}%")
    save_evaluation_metrics(acc, precision, recall, f1)
    return acc, precision, recall, f1

# Model Training
def train_model(model, train_loader, val_loader, epochs=15):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    start_epoch, best_acc = load_checkpoint(model, optimizer)
    
    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss, train_correct = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_correct += (outputs.argmax(1) == labels).sum().item()
        
        # Validation Step
        val_acc, _, _, _ = evaluate_model(model, val_loader, device)
        
        train_acc = train_correct / len(train_loader.dataset) * 100
        print(f"Epoch {epoch+1}/{epochs} | Train Acc: {train_acc:.2f}%")
        
        log_training(epoch + 1, train_acc, val_acc, train_loss)
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(model, optimizer, epoch + 1, best_acc)
            print("🔥 New Best Model Saved!")

        # Clear GPU cache every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.cuda.empty_cache()
            print("🚀 Cleared GPU cache!")

    print(f"✅ Training Complete! Best Validation Accuracy: {best_acc:.2f}%")

# Initialize Dataset and DataLoader
train_dataset = FraudDataset(TRAIN_REAL_PATH, TRAIN_FAKE_PATH, transform)
test_dataset = FraudDataset(TEST_REAL_PATH, TEST_FAKE_PATH, transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Initialize Model and Train
model = FraudDetectionCNN()
train_model(model, train_loader, test_loader)
