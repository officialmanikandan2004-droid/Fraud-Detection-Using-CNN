import os
import pandas as pd

# Define base path for test dataset
base_path = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\data\datasplit\test"

# Define real and fake image folders
real_folder = os.path.join(base_path, "images", "real")  
fake_folder = os.path.join(base_path, "images", "fake")  

# Output CSV file path
output_csv = os.path.join(base_path, "labels.csv")

# Prepare list for labels
data = []

# Process real images (Label = 0)
if os.path.exists(real_folder):
    for file in os.listdir(real_folder):
        if file.lower().endswith((".png", ".jpg", ".jpeg")):  
            data.append([file, 0])

# Process fake images (Label = 1)
if os.path.exists(fake_folder):
    for file in os.listdir(fake_folder):
        if file.lower().endswith((".png", ".jpg", ".jpeg")):  
            data.append([file, 1])

# Convert to DataFrame
df = pd.DataFrame(data, columns=["Filename", "Label"])

# Save to CSV
df.to_csv(output_csv, index=False)

print(f"✅ Test labels saved successfully at: {output_csv}")
