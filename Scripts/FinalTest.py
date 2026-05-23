import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import matplotlib.pyplot as plt
from torchvision.models import resnet50, ResNet50_Weights

# Define the same model structure used in training
class FraudDetectionCNN(torch.nn.Module):
    def __init__(self):
        super(FraudDetectionCNN, self).__init__()
        self.model = resnet50(weights=ResNet50_Weights.DEFAULT)  # ✅ Fixed warning by using weights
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

# Initialize and load the trained model
model = FraudDetectionCNN().to(device)

# Load the checkpoint and check model accuracy
checkpoint = torch.load(model_path, map_location=device)
print(f"🔹 Model Loaded from Epoch: {checkpoint.get('epoch', 'Unknown')}")
print(f"🔹 Best Accuracy Recorded: {checkpoint.get('best_acc', 'Unknown')}%")

# Load model weights with strict=False to avoid mismatches
model.load_state_dict(checkpoint["model_state_dict"], strict=False)
model.eval()

# Define image transformations (same as training)
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])  # ✅ Removed Normalize() to match training preprocessing

# Function to predict a single image and display it
def predict_and_show(image_path):
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"⚠️ Skipping {image_path}: {e}")
        return None, None, None  # Skip if image loading fails

    transformed_image = transform(image).unsqueeze(0).to(device)  # Add batch dimension

    with torch.no_grad():
        output = model(transformed_image)
        probabilities = torch.nn.functional.softmax(output, dim=1)[0]  # Convert to probabilities
        confidence_real = probabilities[0].item() * 100
        confidence_fake = probabilities[1].item() * 100

    class_names = ["Real", "Fake"]
    predicted_label = class_names[torch.argmax(probabilities).item()]

    # Display image and prediction result
    plt.figure(figsize=(6, 6))
    plt.imshow(image)
    plt.axis("off")
    plt.title(f"Prediction: {predicted_label}\n✅ Real: {confidence_real:.2f}% | ❌ Fake: {confidence_fake:.2f}%")
    plt.show()

    return predicted_label, confidence_real, confidence_fake

# Given image path
test_image_path = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\data\preprocessed\test\images\fake\Tp_D_NNN_M_N_nat00009_cha00062_11395.jpg"

# Predict and show results for the single image
predict_and_show(test_image_path)
