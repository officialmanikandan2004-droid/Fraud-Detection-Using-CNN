import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
import time
import os

# Ensure script runs only when executed directly
if __name__ == "__main__":
    # Check for GPU availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Dataset paths
    train_real = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/datasplit/train/images/real"
    train_fake = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/datasplit/train/images/fake"
    test_real = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/datasplit/test/images/real"
    test_fake = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/datasplit/test/images/fake"

    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Load datasets
    train_dataset = datasets.ImageFolder(root="C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/datasplit/train/images", transform=transform)
    test_dataset = datasets.ImageFolder(root="C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/datasplit/test/images", transform=transform)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    # Define CNN model
    class CNNModel(nn.Module):
        def __init__(self):
            super(CNNModel, self).__init__()
            self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
            self.relu = nn.ReLU()
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.fc1 = nn.Linear(32 * 112 * 112, 128)
            self.fc2 = nn.Linear(128, 2)

        def forward(self, x):
            x = self.pool(self.relu(self.conv1(x)))
            x = x.view(x.size(0), -1)
            x = self.relu(self.fc1(x))
            x = self.fc2(x)
            return x

    # Initialize model, loss function, and optimizer
    model = CNNModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Function to save the model
    def save_model(model, save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)  # Ensure directory exists
        torch.save(model.state_dict(), save_path)
        print(f"Model saved at: {save_path}")

    # Training function
    def train_model(model, train_loader, test_loader, criterion, optimizer, num_epochs=10):
        for epoch in range(num_epochs):
            start_time = time.time()
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            train_accuracy = 100 * correct / total
            
            # Validation phase
            model.eval()
            correct = 0
            total = 0
            validation_loss = 0.0
            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    validation_loss += loss.item()
                    _, predicted = torch.max(outputs, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            
            validation_accuracy = 100 * correct / total
            end_time = time.time()
            epoch_time = end_time - start_time
            
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}, "
                  f"Train Acc: {train_accuracy:.2f}%, Val Loss: {validation_loss/len(test_loader):.4f}, "
                  f"Val Acc: {validation_accuracy:.2f}%, Time: {epoch_time:.2f}s")
    
    # Train the model
    train_model(model, train_loader, test_loader, criterion, optimizer, num_epochs=10)

    # Save the model after training
    model_path = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/models/forgery_detection.pth"
    save_model(model, model_path)
