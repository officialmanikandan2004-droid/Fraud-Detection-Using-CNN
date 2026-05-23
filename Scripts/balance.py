import os
import cv2
import numpy as np
import random
from PIL import Image, ImageEnhance

# Define dataset path
fake_images_dir = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\data\datasplit\train\images\fake"

# Set augmentation target
target_fake_count = 9789  # Match real image count
existing_fake_images = [f for f in os.listdir(fake_images_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
current_fake_count = len(existing_fake_images)

# Check how many more we need
needed_images = target_fake_count - current_fake_count
if needed_images <= 0:
    print("✅ Dataset is already balanced. No augmentation needed.")
    exit()

print(f"🔄 Starting augmentation... Need {needed_images} more fake images.")

# Define augmentation functions
def apply_augmentation(image):
    """Apply random augmentations: rotation, flip, brightness, noise"""
    img = Image.fromarray(image)

    # Random rotation (-30 to +30 degrees)
    angle = random.uniform(-30, 30)
    img = img.rotate(angle)

    # Random horizontal flip
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    # Random brightness adjustment (0.7x to 1.3x)
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(random.uniform(0.7, 1.3))

    # Convert back to numpy array
    img_np = np.array(img)

    # Add Gaussian noise
    noise = np.random.normal(0, 25, img_np.shape).astype(np.uint8)  # Mean 0, std 25
    img_np = cv2.add(img_np, noise)

    return img_np

# Process images in batches
batch_size = 500
augmented_count = 0

while augmented_count < needed_images:
    random.shuffle(existing_fake_images)  # Shuffle list
    batch = existing_fake_images[:batch_size]

    for img_name in batch:
        if augmented_count >= needed_images:
            break  # Stop if we've created enough images

        img_path = os.path.join(fake_images_dir, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue  # Skip unreadable images

        # Apply augmentations
        aug_img = apply_augmentation(img)

        # Generate new filename
        new_img_name = f"aug_{augmented_count+1:05d}_{img_name}"
        new_img_path = os.path.join(fake_images_dir, new_img_name)

        # Save new image
        cv2.imwrite(new_img_path, aug_img)
        augmented_count += 1

    print(f"✅ Batch completed. Total Augmented Images: {augmented_count}/{needed_images}")

print("🎉 Augmentation completed successfully!")
