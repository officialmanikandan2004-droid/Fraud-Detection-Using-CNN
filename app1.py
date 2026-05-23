from flask import Flask, request, render_template_string, render_template, session, redirect, url_for
import torch
import torchvision.transforms as transforms
from PIL import Image
import io
import base64
from pathlib import Path
import logging

app = Flask(__name__)
app.secret_key = 'your-secret-key'  # Replace with a secure key in production

# Set up logging
logging.basicConfig(level=logging.DEBUG)

# Define the model class
class FraudDetectionCNN(torch.nn.Module):
    def __init__(self):
        super(FraudDetectionCNN, self).__init__()
        # Initialize ResNet50 without weights
        self.model = torch.hub.load('pytorch/vision', 'resnet50', weights=None)
        # Load pre-downloaded weights
        weights_path = "/path/to/resnet50-11ad3fa6.pth"  # Update this path
        if Path(weights_path).exists():
            self.model.load_state_dict(torch.load(weights_path, map_location='cpu'))
            logging.info(f"Loaded ResNet50 weights from {weights_path}")
        else:
            cache_path = Path.home() / ".cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth"
            if cache_path.exists():
                self.model.load_state_dict(torch.load(cache_path, map_location='cpu'))
                logging.info(f"Loaded ResNet50 weights from cache: {cache_path}")
            else:
                raise FileNotFoundError("ResNet50 weights not found. Please download 'resnet50-11ad3fa6.pth' or ensure cache exists.")
        
        num_features = self.model.fc.in_features
        self.model.fc = torch.nn.Sequential(
            torch.nn.Linear(num_features, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.4),
            torch.nn.Linear(512, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(256, 2)
        )

    def forward(self, x):
        return self.model(x)

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "C:/Users/manig/OneDrive/Desktop/Fraud Detection/Advanced_Image_Forgery_Detection/models/Best_Model90.pth"  # Update this to your model's path
try:
    model = FraudDetectionCNN().to(device)
    if Path(model_path).exists():
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        logging.info(f"Loaded model from {model_path}")
    else:
        raise FileNotFoundError(f"Model file not found at {model_path}")
    model.eval()
except Exception as e:
    logging.error(f"Failed to load model: {str(e)}")
    raise

# Define image transformations
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# Prediction function
def predict_image(image):
    try:
        image = image.convert("RGB")
        transformed_image = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(transformed_image)
            probabilities = torch.nn.functional.softmax(output, dim=1)[0]
            confidence_real = probabilities[0].item() * 100
            confidence_fake = probabilities[1].item() * 100
            predicted_label = "Real" if probabilities[0] > probabilities[1] else "Fake"
        logging.info(f"Prediction: {predicted_label}, Real: {confidence_real:.2f}%, Fake: {confidence_fake:.2f}%")
        return predicted_label, confidence_real, confidence_fake
    except Exception as e:
        logging.error(f"Prediction error: {str(e)}")
        raise

# Login route
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        logging.debug(f"Login attempt: username={username}")
        
        # Mock authentication
        if username == 'user' and password == 'password':
            session['logged_in'] = True
            logging.info("Login successful")
            return redirect(url_for('index'))
        else:
            logging.warning("Invalid login credentials")
            error_html = """
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>Login Error</title>
                <script src="https://cdn.tailwindcss.com"></script>
            </head>
            <body class="bg-gray-100 min-h-screen flex items-covered justify-center p-4">
                <div class="w-full max-w-md bg-white rounded-lg shadow-lg p-8">
                    <h1 class="text-2xl font-bold text-gray-800 text-center mb-6">Login Failed</h1>
                    <p class="text-red-600 text-center mb-4">Invalid username or password. Try 'user' and 'password'.</p>
                    <a href="/login" class="w-full py-3 rounded-lg bg-blue-600 text-white font-semibold hover:bg-blue-700 text-center block">Try Again</a>
                </div>
            </body>
            </html>
            """
            return render_template_string(error_html)
    
    return render_template('login.html')

# Main page (protected)
@app.route('/')
def index():
    if not session.get('logged_in'):
        logging.debug("Redirecting to login: User not authenticated")
        return redirect(url_for('login'))
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    if not session.get('logged_in'):
        logging.debug("Unauthorized predict attempt: Redirecting to login")
        return redirect(url_for('login'))
    
    if 'image' not in request.files:
        logging.error("No image uploaded")
        return "No image uploaded", 400
    
    file = request.files['image']
    if file.filename == '':
        logging.error("No image selected")
        return "No image selected", 400

    try:
        image = Image.open(file)
        predicted_label, confidence_real, confidence_fake = predict_image(image)
        
        # Convert image to base64 for display
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        # Render results
        result_html = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Prediction Result</title>
            <script src="https://cdn.tailwindcss.com"></script>
        </head>
        <body class="bg-gray-100 min-h-screen flex flex-col items-center p-4">
            <header class="w-full max-w-4xl mb-8 text-center">
                <h1 class="text-3xl font-bold text-gray-800">Prediction Result</h1>
            </header>
            <main class="w-full max-w-4xl bg-white rounded-lg shadow-lg p-6">
                <img src="data:image/png;base64,{{ img_str }}" alt="Uploaded Image" class="max-w-full h-auto rounded-lg mx-auto mb-4">
                <div class="p-4 bg-gray-50 rounded-lg">
                    <p class="text-lg"><span class="font-bold">Prediction:</span> {{ predicted_label }}</p>
                    <p class="text-lg"><span class="font-bold">Real:</span> {{ confidence_real|round(2) }}%</p>
                    <p class="text-lg"><span class="font-bold">Fake:</span> {{ confidence_fake|round(2) }}%</p>
                </div>
                <a href="/" class="mt-6 inline-block py-3 px-6 rounded-lg bg-blue-600 text-white font-semibold hover:bg-blue-700">Back to Upload</a>
            </mainstrategies
                <a href="/logout" class="mt-4 inline-block py-2 px-4 bg-red-600 text-white rounded-lg hover:bg-red-700">Logout</a>
            </main>
            <footer class="mt-8 text-gray-600 text-center">
                <p>Powered by MV Groups</p>
            </footer>
        </body>
        </html>
        """
        return render_template_string(result_html, 
                                   img_str=img_str, 
                                   predicted_label=predicted_label, 
                                   confidence_real=confidence_real, 
                                   confidence_fake=confidence_fake)
    except Exception as e:
        logging.error(f"Error processing image: {str(e)}")
        return f"Error processing image: {str(e)}", 500

# Logout route
@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    logging.info("User logged out")
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)