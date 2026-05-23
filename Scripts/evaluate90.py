import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os
import json
from PIL import Image
import glob

# Paths
MODEL_SAVE_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/models/Best_Model90.pth"
EVAL_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/evaluation result/eval.json"
TEST_REAL_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/preprocessed/test/images/real"
TEST_FAKE_PATH = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/preprocessed/test/images/fake"

# Image Transformations
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

# Custom Dataset
class FraudDataset(Dataset):
    def __init__(self, real_path, fake_path, transform=None):
        self.transform = transform
        self.data = []
        self.labels = []
        
        for img_path in glob.glob(os.path.join(real_path, "*.jpg")):
            self.data.append(img_path)
            self.labels.append(0)
        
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

# Load Model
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

# Load and Evaluate Model
def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FraudDetectionCNN()
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device)['model_state_dict'])
    model.to(device)
    model.eval()
    
    test_dataset = FraudDataset(TEST_REAL_PATH, TEST_FAKE_PATH, transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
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
    
    eval_metrics = {'accuracy': acc, 'precision': precision, 'recall': recall, 'f1_score': f1}
    with open(EVAL_PATH, "w") as f:
        json.dump(eval_metrics, f, indent=4)
    print("📊 Evaluation metrics saved!")

if __name__ == "__main__":
    evaluate_model()