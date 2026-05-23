import torch
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Define the same model used in training
class FraudDetectionCNN(torch.nn.Module):
    def __init__(self):
        super(FraudDetectionCNN, self).__init__()
        self.model = resnet50(weights=ResNet50_Weights.DEFAULT)
        num_features = self.model.fc.in_features
        self.model.fc = torch.nn.Sequential(
            torch.nn.Linear(num_features, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.4),
            torch.nn.Linear(512, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(256, 2)  # Binary classification (Real, Fake)
        )

    def forward(self, x):
        return self.model(x)

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\models\Best_Model90.pth"

model = FraudDetectionCNN().to(device)
checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"], strict=False)
model.eval()

# Define image transformations (same as training)
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# Paths to test datasets
test_real_dir = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\data\preprocessed\test\images\real"
test_fake_dir = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\data\preprocessed\test\images\fake"

# Load all test images
def load_test_images(directory, label):
    images = []
    labels = []
    for file_name in os.listdir(directory):
        image_path = os.path.join(directory, file_name)
        images.append(image_path)
        labels.append(label)  # 0 for Real, 1 for Fake
    return images, labels

real_images, real_labels = load_test_images(test_real_dir, 0)  # 0 for Real
fake_images, fake_labels = load_test_images(test_fake_dir, 1)  # 1 for Fake

# Combine both real and fake test images
test_images = real_images + fake_images
test_labels = real_labels + fake_labels

# Function to predict all test images
def predict_images(images):
    predictions = []
    for image_path in images:
        image = Image.open(image_path).convert("RGB")
        transformed_image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(transformed_image)
            predicted_label = torch.argmax(output, dim=1).item()
        
        predictions.append(predicted_label)
    return predictions

# Get predictions
predicted_labels = predict_images(test_images)

# Compute confusion matrix
cm = confusion_matrix(test_labels, predicted_labels)
report = classification_report(test_labels, predicted_labels, target_names=["Real", "Fake"])

# Display confusion matrix
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

# Print detailed classification report
print(report)
