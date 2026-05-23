import os
import shutil

# Define dataset paths
base_dir = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\data\datasplit"
train_images_dir = os.path.join(base_dir, "train", "images")
test_images_dir = os.path.join(base_dir, "test", "images")

# Create subfolders for real and fake images
for dataset in [train_images_dir, test_images_dir]:
    os.makedirs(os.path.join(dataset, "real"), exist_ok=True)
    os.makedirs(os.path.join(dataset, "fake"), exist_ok=True)

# Rules for classification
real_prefixes = ["Au", "_O_"]  # Authentic / Original
fake_prefixes = ["Tp", "_F_"]  # Tampered / Forged

# Function to classify and move images
def classify_and_move(images_dir):
    for img_name in os.listdir(images_dir):
        img_path = os.path.join(images_dir, img_name)

        # Ensure it's a file (not a folder)
        if not os.path.isfile(img_path):
            continue

        # Categorize based on filename pattern
        if any(prefix in img_name for prefix in real_prefixes):
            dest_folder = "real"
        elif any(prefix in img_name for prefix in fake_prefixes):
            dest_folder = "fake"
        else:
            print(f"⚠️ Skipping {img_name} (Unknown category)")
            continue  # Skip unknown files

        # Move image only if not already sorted
        dest_path = os.path.join(images_dir, dest_folder, img_name)
        if not os.path.exists(dest_path):  
            shutil.move(img_path, dest_path)
            print(f"✅ Moved {img_name} → {dest_folder}")
        else:
            print(f"🔄 Already in {dest_folder}: {img_name}")

# Apply to train and test images
classify_and_move(train_images_dir)
classify_and_move(test_images_dir)

print("🎉 Image sorting into 'real' and 'fake' completed successfully!")
