import torch
import torchvision.transforms as transforms
from PIL import Image
import os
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

# Function to predict a single image
def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)  # Add batch dimension

    with torch.no_grad():
        output = model(image)
        probabilities = torch.nn.functional.softmax(output, dim=1)[0]  # Convert to probabilities
        confidence_real = probabilities[0].item() * 100
        confidence_fake = probabilities[1].item() * 100

    class_names = ["Real", "Fake"]
    predicted_label = class_names[torch.argmax(probabilities).item()]

    return predicted_label, confidence_real, confidence_fake

# Path to test image (Change this for different test images)
test_image_path = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\data\datasplit\test\images\real\Au_art_30623.jpg"

# Check and predict
if os.path.exists(test_image_path):
    result, conf_real, conf_fake = predict_image(test_image_path)
    print(f"🔍 Prediction: {result}")
    print(f"✅ Real Confidence: {conf_real:.2f}%")
    print(f"❌ Fake Confidence: {conf_fake:.2f}%")
else:
    print("⚠️ Test image not found. Provide a valid image path.")
