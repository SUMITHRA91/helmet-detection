# AI-Based Helmet Detection System

## Overview

The AI-Based Helmet Detection System is a real-time computer vision application designed to detect whether two-wheeler riders are wearing helmets using Artificial Intelligence and YOLO (You Only Look Once) object detection. The system processes images and video streams to identify riders and classify helmet usage, helping automate road safety monitoring and detect potential helmet violations.

Built using Python, YOLO, OpenCV, and Streamlit, the application provides an interactive interface for uploading images or videos and visualizing detection results. It aims to improve traffic safety monitoring, reduce manual inspection efforts, and support intelligent surveillance systems.

## Key Features

- **AI-Based Helmet Detection:** Uses YOLO object detection to identify helmet usage among two-wheeler riders.
- **Real-Time Video Analysis:** Processes video streams and detects helmet-related violations.
- **Image-Based Detection:** Allows users to upload images for helmet detection and classification.
- **Object Detection and Classification:** Identifies relevant objects and determines helmet compliance based on the trained detection model.
- **Visual Detection Results:** Displays detected objects with bounding boxes and classification labels.
- **Interactive Streamlit Interface:** Provides a simple, user-friendly interface for uploading media and viewing detection results.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| AI / Deep Learning | YOLO |
| Computer Vision | OpenCV |
| Web Interface | Streamlit |
| Image Processing | NumPy, OpenCV |
| Model Inference | YOLO Detection Model |

## System Workflow

1. User uploads an image or video through the Streamlit interface.
2. The application processes the input using OpenCV.
3. The YOLO model performs object detection.
4. The system identifies riders and helmet-related objects.
5. Detection results are classified according to the trained model.
6. Bounding boxes and labels are displayed through the Streamlit interface.

## Project Structure

```text
Helmet-Detection/
│
├── app.py                  # Streamlit application
├── best.pt                 # Trained YOLO model
├── requirements.txt        # Project dependencies
├── README.md               # Project documentation
│
├── images/                 # Sample input images
├── videos/                 # Sample input videos
└── runs/                   # Detection outputs (if generated)
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd Helmet-Detection
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## Applications

- Intelligent traffic surveillance.
- Road safety monitoring.
- Automated helmet compliance detection.
- Smart city traffic management.
- Computer vision-based safety systems.

## Future Enhancements

- Integration with live CCTV camera feeds.
- Automatic number plate recognition (ANPR).
- Helmet violation logging and reporting.
- Real-time violation alerts.
- Database integration for detection history.

## Author

**Sumithra C**

AI-Based Helmet Detection System | Computer Vision | Deep Learning | YOLO
