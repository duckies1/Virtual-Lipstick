# 💄 Virtual Lipstick Model

This is a simple **Virtual Lipstick Model** that adds **red lipstick** to your lips using your **webcam**.  
It uses **dlib** for face landmark detection and **OpenCV** for real-time image processing.

---

## 🧠 How It Works

The model detects your face and identifies 68 facial landmarks.  
It then overlays a red tint on the lip region, simulating a virtual lipstick effect in real time.

---

## 📥 Setup Instructions

### 1. Download the Model File

Download the **shape predictor** model from the link below and place it inside a folder named `models/`:

🔗 [Download shape_predictor_68_face_landmarks.dat](https://www.kaggle.com/datasets/sergiovirahonda/shape-predictor-68-face-landmarksdat)

---

### 2. Install Dependencies

Make sure you have **Python 3.12.4** installed, then run these commands:

```bash
# Clone the repository
git clone https://github.com/your-username/virtual-lipstick-model.git
cd virtual-lipstick-model

# (Optional) Create a virtual environment
python -m venv venv
venv\Scripts\activate  # On Windows
# or
source venv/bin/activate  # On macOS/Linux

# Install all required packages
pip install -r requirements.txt
```

### 3. Run the script

```bash
python main.py
```
