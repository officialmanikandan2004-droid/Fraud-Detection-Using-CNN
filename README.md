\# 🔍 Fraud Detection Using CNN

\### Advanced Image Forgery Detection System



<p align="center">

&nbsp; <img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge\&logo=python"/>

&nbsp; <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge\&logo=pytorch"/>

&nbsp; <img src="https://img.shields.io/badge/Flask-2.0-black?style=for-the-badge\&logo=flask"/>

&nbsp; <img src="https://img.shields.io/badge/ResNet--50-Transfer%20Learning-green?style=for-the-badge"/>

&nbsp; <img src="https://img.shields.io/badge/Accuracy-96.8%25-brightgreen?style=for-the-badge"/>

</p>



<p align="center">

&nbsp; <b>Department of Computer Applications — BCA Artificial Intelligence</b><br/>

&nbsp; B.S. Abdur Rahman Crescent Institute of Science and Technology, Chennai

</p>



---



\## 👨‍💻 Authors



| Name | Register Number |

|------|----------------|

| Manikandan S | 221541601012 |

| Vishnu Varthan K | 221541601043 |



\*\*Supervisor:\*\* Dr. M. Mohamed Divan Masood, Assistant Professor



---



\## 📌 Project Overview



This project presents an \*\*Enhanced CNN-based Image Forgery Detection System\*\* capable of identifying multiple types of digital image manipulations — including \*\*splicing, copy-move, retouching, and resampling\*\* — within a single unified web platform.



Unlike traditional tools that focus on a single forgery type, this system leverages a \*\*pre-trained ResNet-50 backbone\*\* with custom fully connected layers, deployed via a \*\*Flask web application\*\*, to deliver real-time predictions with confidence scores.



> 📄 Paper presented at \*\*ICCTACT 2025\*\* — International Conference on Contemporary Trends in Advanced Computing Technologies, New Prince Shri Bhavani Arts and Science College, Chennai (15th March 2025).



---



\## 🎯 Key Features



\- ✅ Detects \*\*4 forgery types\*\*: Splicing, Copy-Move, Retouching, Resampling

\- ✅ \*\*96.8% accuracy\*\* on CASIA v2 dataset

\- ✅ Real-time predictions via \*\*Flask web app\*\*

\- ✅ \*\*Confidence scores\*\* for both Real and Fake classes

\- ✅ \*\*Tamper-proof logging\*\* to database for forensic traceability

\- ✅ Preprocessing with \*\*ELA (Error Level Analysis)\*\* \& \*\*SRM (Spatial Rich Model)\*\* filtering

\- ✅ Secure \*\*user authentication\*\* with session management

\- ✅ GPU-accelerated inference support



---



\## 🏗️ System Architecture



```

Input Image (JPEG)

&nbsp;      │

&nbsp;      ▼

┌─────────────────────────┐

│  Preprocessing Module   │  ← ELA, SRM, Resize (256×256), Normalize

└────────────┬────────────┘

&nbsp;            │

&nbsp;            ▼

┌─────────────────────────┐

│   Enhanced CNN Model    │  ← ResNet-50 Backbone (Transfer Learning)

│   (FraudDetectionCNN)   │  ← Custom FC Layers: 2048→512→256→2

│                         │  ← Dropout (0.4, 0.3) + ReLU

└────────────┬────────────┘

&nbsp;            │

&nbsp;            ▼

┌─────────────────────────┐

│   Softmax Prediction    │  ← Real / Fake + Confidence %

└────────────┬────────────┘

&nbsp;            │

&nbsp;            ▼

┌─────────────────────────┐

│  Logging \& Storage      │  ← LOG\_PATH, EVAL\_PATH (tamper-proof)

└─────────────────────────┘

```



---



\## 📂 Repository Structure



```

Fraud-Detection-Using-CNN/

│

├── app.py                          # Flask web application

├── enhanced.py                     # CNN model training script

├── requirements.txt                # Python dependencies

├── README.md                       # Project documentation

│

├── models/

│   └── Best\_Model90.pth            # Trained model weights (see note below)

│

├── templates/

│   ├── login.html                  # Login page

│   └── index.html                  # Image upload page

│

├── static/

│   └── css/                        # Styling files

│

├── data/

│   ├── preprocessed/

│   │   ├── train/

│   │   │   ├── images/real/        # Real training images

│   │   │   └── images/fake/        # Fake training images

│   │   └── test/

│   │       ├── images/real/        # Real test images

│   │       └── images/fake/        # Fake test images

│   └── README\_dataset.md           # Dataset download instructions

│

├── logs/

│   └── training\_log.txt            # Epoch-wise training logs

│

├── evaluation result/

│   └── eval.json                   # Accuracy, Precision, Recall, F1

│

├── archi\&optimze/

│   ├── model\_architecture.pth

│   └── optimizer\_state.pth

│

└── docs/

&nbsp;   ├── Fraud\_Detection\_PPT.pdf     # Project presentation

&nbsp;   └── Fraud\_2nd\_Review\_FINAL.pdf  # Project report

```



---



\## 📊 Datasets



> ⚠️ \*\*Datasets are NOT included\*\* in this repository due to size constraints (~2GB). Download them separately using the links below.



| Dataset | Images | Forgery Types | Download |

|---------|--------|---------------|----------|

| \*\*CASIA v2\*\* | 12,614 (7,491 real + 5,123 fake) | Splicing, Copy-Move | \[CASIA Dataset](https://github.com/namtpham/casia2groundtruth) |

| \*\*CoMoFoD\*\* | 5,200 (2,600 real + 2,600 fake) | Copy-Move + Post-processing | \[CoMoFoD Dataset](https://www.vcl.fer.hr/comofod/) |



After downloading, organize as shown in the repository structure above.



---



\## 📈 Results



\### Performance Metrics



| Dataset | Accuracy | Precision | Recall | F1-Score |

|---------|----------|-----------|--------|----------|

| CASIA v2 | \*\*96.8%\*\* | 96.7% | 96.5% | 96.6% |

| CoMoFoD | \*\*95.4%\*\* | 95.2% | 95.1% | 95.1% |



\### Per-Forgery Accuracy (CASIA v2)



| Forgery Type | Accuracy |

|-------------|----------|

| Splicing | 97.2% |

| Copy-Move | 96.5% |

| Retouching | 95.8% |

| Resampling | 96.1% |



> Traditional methods averaged ~82% on the same datasets. Our Enhanced CNN achieves a \*\*14.8% improvement\*\*.



---



\## ⚙️ Installation \& Setup



\### 1. Clone the Repository



```bash

git clone https://github.com/YOUR\_USERNAME/Fraud-Detection-Using-CNN.git

cd Fraud-Detection-Using-CNN

```



\### 2. Create a Virtual Environment



```bash

python -m venv venv



\# Windows

venv\\Scripts\\activate



\# macOS/Linux

source venv/bin/activate

```



\### 3. Install Dependencies



```bash

pip install -r requirements.txt

```



\### 4. Download Model Weights



Download the trained model (`Best\_Model90.pth`) from the \[Releases](../../releases) section and place it inside the `models/` folder.



Also download ResNet-50 pretrained weights:

```bash

\# The app will auto-load from PyTorch cache, or manually place:

\# resnet50-11ad3fa6.pth → ~/.cache/torch/hub/checkpoints/

```



\### 5. Run the Flask App



```bash

python app.py

```



Open your browser and go to: `http://127.0.0.1:5000`



\*\*Default credentials (for testing):\*\*

\- Username: `user`

\- Password: `password`



---



\## 🧠 Model Training (Optional)



If you want to retrain the model from scratch:



```bash

python enhanced.py

```



Update the dataset paths in `enhanced.py` before running:



```python

TRAIN\_REAL\_PATH = "data/preprocessed/train/images/real"

TRAIN\_FAKE\_PATH = "data/preprocessed/train/images/fake"

TEST\_REAL\_PATH  = "data/preprocessed/test/images/real"

TEST\_FAKE\_PATH  = "data/preprocessed/test/images/fake"

```



Training config:

\- Epochs: 15 (extendable)

\- Batch size: 32

\- Optimizer: Adam (lr = 1e-4)

\- Loss: CrossEntropyLoss

\- GPU: Auto-detected (CUDA)



---



\## 🖼️ Application Screenshots



| Login Page | Upload Page | Result — Real | Result — Fake |

|-----------|-------------|---------------|---------------|

| Secure login with session management | JPEG image upload with preview | Prediction: Real (94.34%) | Prediction: Fake (100%) |



---



\## 🔬 Tech Stack



| Layer | Technology |

|-------|-----------|

| Deep Learning | PyTorch, ResNet-50 |

| Web Framework | Flask 2.0 |

| Preprocessing | OpenCV, PIL, NumPy |

| Evaluation | scikit-learn |

| Frontend | HTML, CSS, TailwindCSS |

| Image Analysis | ELA, SRM Filtering |

| Dataset | CASIA v2, CoMoFoD |



---



\## 📚 References



1\. Chen et al., "A systematic review of CNNs for anomaly detection," JMLR, 2024.

2\. Barad and Goswami, "Transfer learning-based CNN for image forgery detection," IJCV, 2023.

3\. Mehrjardi et al., "CNN-based methods for copy-move and splicing forgery detection," ACM TOMM, 2024.

4\. Joudar et al., "CNN-based passive forgery detection against deepfakes," IEEE Access, 2024.

5\. Kwon et al., "CAT-Net: CNN-based model for splicing detection," IEEE TIP, 2023.



Full references available in the \[project report](docs/Fraud\_2nd\_Review\_FINAL.pdf).



---



\## 📜 License



This project is submitted as an academic final year project at \*\*B.S. Abdur Rahman Crescent Institute of Science and Technology\*\*. For academic use only.



---



\## 🙏 Acknowledgements



\- \*\*Supervisor:\*\* Dr. M. Mohamed Divan Masood, Assistant Professor, Dept. of Computer Applications

\- \*\*Institution:\*\* B.S. Abdur Rahman Crescent Institute of Science and Technology, Chennai

\- Conference: \*\*ICCTACT 2025\*\*, New Prince Shri Bhavani Arts and Science College



---



<p align="center">Made with ❤️ by Manikandan S \& Vishnu Varthan K</p>



