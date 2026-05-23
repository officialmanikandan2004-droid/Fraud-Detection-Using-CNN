from PIL import Image
import os

# Define all folders to resize
folders = [
    "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/datasplit/train/images/real",
    "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/datasplit/train/images/fake",
    "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/datasplit/test/images/real",
    "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/data/datasplit/test/images/fake"
]

# Output folder (saving resized images here)
output_base = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\data\prepared"

# Resize and save function
def resize_images(input_folder, output_folder, size=(256, 256)):
    os.makedirs(output_folder, exist_ok=True)
    for img_name in os.listdir(input_folder):
        img_path = os.path.join(input_folder, img_name)
        with Image.open(img_path) as img:
            img_resized = img.resize(size)  # Resize to 256x256
            img_resized.save(os.path.join(output_folder, img_name))  # Save resized image

# Process all folders
for folder in folders:
    output_folder = folder.replace("datasplit", "preprocessed")  # Change 'datasplit' to 'preprocessed'
    resize_images(folder, output_folder, size=(256, 256))

print("✅ All images resized to 256x256 and saved successfully!")
