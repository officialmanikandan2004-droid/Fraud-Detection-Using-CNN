import matplotlib.pyplot as plt

# Define final epochs (1 to 15)
epochs = list(range(1, 16))

# Final training and validation metrics
train_acc = [78.72, 86.98, 91.12, 93.12, 94.62, 94.93, 95.66, 96.37, 95.99, 96.74, 97.02, 97.28, 97.49, 97.70, 97.88]
val_acc = [78.84, 82.95, 84.01, 85.38, 85.61, 85.46, 85.92, 85.19, 86.33, 86.30, 86.52, 86.91, 86.11, 86.75, 86.91]
precision = [77.46, 81.26, 81.68, 82.37, 82.66, 82.89, 83.28, 82.28, 83.81, 83.73, 84.13, 84.53, 83.97, 85.20, 84.53]
recall = [69.03, 76.53, 79.30, 84.01, 84.07, 82.31, 83.28, 82.98, 83.69, 83.73, 83.68, 84.28, 82.45, 82.55, 84.28]
f1_score = [70.94, 78.23, 80.31, 83.09, 83.29, 82.59, 83.28, 82.61, 83.75, 83.73, 83.90, 84.40, 83.14, 83.69, 84.40]

# Plot final training progress
plt.figure(figsize=(10, 6))
plt.plot(epochs, train_acc, marker='o', linestyle='-', label="Train Accuracy", color='blue')
plt.plot(epochs, val_acc, marker='o', linestyle='-', label="Validation Accuracy", color='green')
plt.plot(epochs, precision, marker='s', linestyle='--', label="Precision", color='red')
plt.plot(epochs, recall, marker='d', linestyle='--', label="Recall", color='purple')
plt.plot(epochs, f1_score, marker='x', linestyle='--', label="F1-Score", color='orange')

# Labels and title
plt.xlabel("Epochs")
plt.ylabel("Percentage (%)")
plt.title("Final Training Progress: Accuracy, Precision, Recall, and F1-Score")
plt.legend()
plt.grid(True)

# Show the final progress chart
plt.show()
