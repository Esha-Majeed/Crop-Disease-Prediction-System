# 🌿 Crop Disease Prediction System

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/release/python-3130/)
[![Django 6.0](https://img.shields.io/badge/django-6.0-092e20.svg)](https://www.djangoproject.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-FF6F00.svg)](https://tensorflow.org)
[![HuggingFace](https://img.shields.io/badge/🤗-Hugging%20Face-yellow.svg)](https://huggingface.co/danish-dev/crop-disease-model)
[![Groq API](https://img.shields.io/badge/Groq%20API-Llama--3.3-orange.svg)](https://groq.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An intelligent, web-based crop disease detection system powered by Deep Learning (CNN) and built with Django. Designed to empower farmers and agronomists with instant, accurate leaf disease diagnostics and real-time AI agricultural chat support — right from their browser.

---

## 📌 Table of Contents

- [Vision](#-vision)
- [Key Features](#-key-features)
- [Tech Stack](#️-tech-stack)
- [Project Structure](#-project-structure)
- [Supported Crops & Diseases](#-supported-crops--diseases)
- [Installation](#-installation)
- [How to Run](#️-how-to-run)
- [AI Chatbot Integration](#-ai-chatbot-integration)
- [Specimen History Gallery](#-specimen-history-gallery)
- [Model preloading & SQLite Optimization](#-model-preloading--sqlite-optimization)
- [User Authentication](#-user-authentication)
- [Application Pages](#-application-pages)
- [Developed By](#-developed-by)
- [License](#-license)

---

## 🚀 Vision

Agriculture faces massive crop losses every year due to undetected plant diseases. This system bridges the gap between advanced AI technology and real-world farming by providing a robust, user-friendly diagnostic tool — no specialist needed. Just upload a leaf image, get an instant AI-powered diagnosis, and chat with our agricultural AI assistant for custom treatment plans.

---

## ✨ Key Features

- 📸 **Instant Image Analysis** — Upload a leaf image and receive results within seconds.
- 🧠 **AI-Powered CNN Model** — State-of-the-art Convolutional Neural Network trained to identify 38 disease classes.
- 📡 **Live Camera Capture** — Use your smartphone or webcam directly in the browser to snap and analyze leaf specimens.
- 💬 **Grok-Powered AI Chatbot** — Interactive floating glassmorphic chat widget powered by Groq API (`llama-3.3-70b-versatile`) to ask agricultural questions and receive real-time, expert guidance. Chats are securely stored in the database!
- 🗃️ **Specimen History Dashboard** — A beautiful, responsive gallery displaying all previous diagnoses with uploaded leaf thumbnails, predicted disease names, confidence scores, and a "Reload Specimen" utility.
- ⚡ **Holographic Neural Loader** — A full-screen radar scanner overlay showing animated terminal logs (e.g. `Analyzing green channel HSV levels...`) when a specimen is uploaded. Eliminates feel of wait time completely!
- ⚙️ **Automated Admin Uploads** — Upload leaf images directly via the Django Admin page, leave result fields blank, and let the AI automatically process, predict, and auto-populate the data in the background on database save!
- 🔐 **User Authentication System** — Secure signup, login, and logout. Chatbot is conditionally hidden on authentication pages for premium UI layout.

---

## 🛠️ Tech Stack

| Component | Technology |
|:---|:---|
| **Backend** | Python 3.13, Django 6.0.3 |
| **Deep Learning** | TensorFlow, Keras |
| **AI Agricultural Chat** | Groq API (`llama-3.3-70b-versatile`) |
| **Model Hosting** | Hugging Face Hub (`danish-dev/crop-disease-model`) |
| **Image Processing** | Pillow, NumPy, OpenCV |
| **Frontend** | HTML5, CSS3 (Glassmorphism & custom variables), JavaScript (Vanilla ES6) |
| **Database** | SQLite3 (optimized with extended timeout and atomic concurrency protection) |
| **Media Storage** | Django FileSystemStorage (local `media/` folder) |

---

## 📁 Project Structure

```
crop_disease_prediction/
├── crop_disease_project/        # Django project settings
│   ├── settings.py              # App settings, DB timeout, Groq & HF config
│   ├── urls.py                  # Root URL routing
│   ├── wsgi.py
│   └── asgi.py
│
├── prediction/                  # Main Django app
│   ├── views.py                 # All view logic, inference, Groq Chat API
│   ├── urls.py                  # App-level URL patterns
│   ├── models.py                # Database tables (Contact, ChatMessage, CropPrediction)
│   ├── apps.py                  # Startup preloading logic (background thread)
│   ├── templates/
│   │   └── prediction/
│   │       ├── base.html        # Shared navbar, chatbot widget, cache versioning
│   │       ├── home.html        # Main workspace, History Grid, Scanner Overlay
│   │       ├── disease.html     # Disease reference library (38 classes)
│   │       ├── how_it_works.html# AI pipeline explanation
│   │       ├── about.html       # Project & developer info
│   │       ├── contact.html     # Contact form page
│   │       ├── login.html       # Login form
│   │       └── signup.html      # Registration form
│   ├── admin.py                 # Django admin registration
│   └── migrations/
│
├── static/
│   ├── css/
│   │   └── chat-widget.css      # Floating chat styling (Glassmorphic variables)
│   ├── js/
│   │   └── chat-widget.js       # Toggle controllers & CSRF-secured Groq AJAX calls
│   └── images/
│       └── pipeline/            # Phase diagrams
│
├── media/                       # User-uploaded crop specimens
├── db.sqlite3                   # SQLite database
├── manage.py
├── requirements.txt
└── README.md
```

---

## 🌱 Supported Crops & Diseases

The CNN model detects **38 classes** across **14 crop types**:

| Crop | Diseases Detected |
|:---|:---|
| **Apple** | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| **Blueberry** | Healthy |
| **Cherry** | Powdery Mildew, Healthy |
| **Corn (Maize)** | Cercospora Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| **Grape** | Black Rot, Esca (Black Measles), Leaf Blight, Healthy |
| **Orange** | Citrus Greening |
| **Peach** | Bacterial Spot, Healthy |
| **Bell Pepper** | Bacterial Spot, Healthy |
| **Potato** | Early Blight, Late Blight, Healthy |
| **Raspberry** | Healthy |
| **Soybean** | Healthy |
| **Squash** | Powdery Mildew |
| **Strawberry** | Leaf Scorch, Healthy |
| **Tomato** | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |

---

## 💬 AI Chatbot Integration

The floating chatbot is integrated directly with the **Groq API**:
- **Model:** `llama-3.3-70b-versatile`
- **Security:** CSRF-protected AJAX endpoint requests.
- **Persistence:** Chat conversations are recorded in `ChatMessage` model and linked directly to the logged-in user.
- **Toggle Visibility:** Double-action controls allowing the chat widget to be closed via the close button (`chat-close-btn`) or toggled using the comment button (`chat-widget-toggle`). Automatically hidden on login and signup pages.

---

## 🗃️ Specimen History Gallery

Every specimen analyzed (by camera scan or drag-and-drop upload) is stored in the database:
- **Database Model:** `CropPrediction`
- **History grid:** Displayed inside the user dashboard showing a high-tech card index with leaf thumbnail, disease diagnosis, confidence levels, and exact time of creation.
- **Admin Panel Automation:** When adding a crop prediction directly from Django Admin, you only need to select a user and upload the image. Django will run the deep learning prediction in a background method and auto-populate the `plant`, `disease`, and `confidence` fields upon saving!

---

## ⚡ Model Preloading & SQLite Optimization

To solve common database bottlenecks and model loading lag:
1. **Background Startup Preloading (`apps.py`):** The massive Keras model is loaded inside a daemon thread when the server starts up. This makes initial server boot instantaneous while ensuring the model is preloaded and ready to run predictions in less than a second once the user uploads an image.
2. **SQLite Concurrency Settings (`settings.py`):** Configured `'timeout': 60` within database settings to allow transaction queues up to 60 seconds. Prevents any `database is locked` errors during simultaneous admin saves or multiple concurrent users.

---

## 📥 Installation

### 1. Prerequisites
- **Python 3.11** or **Python 3.13**
- Active internet connection for automatic initial model download.

### 2. Setup environment
```bash
# Clone the repository
git clone https://github.com/your-username/crop_disease_prediction.git
cd crop_disease_prediction

# Create & activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

---

## ⚙️ How to Run

### Step 1 — Apply migrations
```bash
python manage.py makemigrations
python manage.py migrate
```

### Step 2 — Start the server
```bash
python manage.py runserver
```

### Step 3 — Access CropAI
Open browser at: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)  
Go to **`/admin`** to log in as admin and manage predictions, chats, and manually upload images with auto-analysis.

---

## 👩‍💻 Developed By

**Esha Majeed**  
*Final Year Project — BS Software Engineering*  
*Department of Computer Science*  
*University of Agriculture (UAF), Faisalabad, Pakistan*  

**Supervisor:** **Sir Kareem Ullah**  

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

<p align="center">Made with ❤️ for Sustainable Agriculture | Empowering Farmers with AI</p>
