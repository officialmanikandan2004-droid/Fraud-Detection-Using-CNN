import os

# Define dataset paths
train_real_dir = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\data\preprocessed\train\images\real"
train_fake_dir = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\data\preprocessed\train\images\fake"
test_real_dir = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\data\preprocessed\test\images\real"
test_fake_dir = r"C:\Users\manig\OneDrive\Desktop\Fraud Detection\Advanced_Image_Forgery_Detection\data\preprocessed\test\images\fake"

# Function to count images in a directory
def count_images(directory):
    return len([f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))])

# Count images
train_real_count = count_images(train_real_dir)
train_fake_count = count_images(train_fake_dir)
test_real_count = count_images(test_real_dir)
test_fake_count = count_images(test_fake_dir)

# Print results
print("📌 **Dataset Image Count Summary**")
print(f"🟢 Train (Real) Images: {train_real_count}")
print(f"🔴 Train (Fake) Images: {train_fake_count}")
print(f"🟢 Test  (Real) Images: {test_real_count}")
print(f"🔴 Test  (Fake) Images: {test_fake_count}")

# Check class balance ratio
train_ratio = train_real_count / (train_real_count + train_fake_count) if (train_real_count + train_fake_count) > 0 else 0
test_ratio = test_real_count / (test_real_count + test_fake_count) if (test_real_count + test_fake_count) > 0 else 0

print("\n⚖️ **Class Balance Ratio**")
print(f"Train Dataset: {train_ratio*100:.2f}% Real | {(1-train_ratio)*100:.2f}% Fake")
print(f"Test Dataset:  {test_ratio*100:.2f}% Real | {(1-test_ratio)*100:.2f}% Fake")
