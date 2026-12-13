# Vehicle Detection and Counting System

A computer vision project that detects, tracks, and counts vehicles in traffic videos using YOLO, ByteTrack, OpenCV, and Streamlit.

## Project Overview

The Vehicle Detection and Counting System processes traffic videos to identify different vehicle categories, track individual vehicles across video frames, and calculate the total number of unique tracked vehicles.

The application provides a Streamlit interface where users can upload traffic videos, view detection results, monitor vehicle counts, and download the processed video.

## Features

- **Vehicle Detection:** Detects cars, motorcycles, buses, and trucks using a pretrained YOLOv8 model.
- **Object Tracking:** Uses ByteTrack to maintain vehicle identities across consecutive frames.
- **Vehicle Counting:** Counts unique tracked vehicle IDs.
- **Category-wise Analysis:** Displays separate counts for cars, motorcycles, buses, and trucks.
- **Video Processing:** Processes uploaded traffic videos frame by frame.
- **Live Preview:** Displays processed frames with bounding boxes and tracking IDs.
- **Partial Results:** Allows users to stop processing and view the results collected so far.
- **Processed Video Download:** Allows users to download the annotated output video.

## Technologies Used

| Technology | Purpose                             |
| ---------- | ----------------------------------- |
| Python     | Main programming language           |
| YOLOv8     | Vehicle detection                   |
| ByteTrack  | Object tracking                     |
| OpenCV     | Video processing and bounding boxes |
| Streamlit  | Web application interface           |
| NumPy      | Image and array operations          |

## Vehicle Classes

The pretrained COCO model supports the following vehicle categories used in this project:

| Vehicle    | COCO Class ID |
| ---------- | ------------: |
| Car        |             2 |
| Motorcycle |             3 |
| Bus        |             5 |
| Truck      |             7 |

## Project Structure

```text
Vehicle_detection/
│
├── app.py
├── detection.ipynb
├── yolov8s.pt
│
├── video/
├── images/
├── runs/
│
├── .gitignore
└── README.md
```

Note: Model weights, input videos, generated outputs, and the virtual environment are excluded from Git where configured in `.gitignore`.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/AnandP-TechVehicle-Detection-and-Counting.git
```

### 2. Navigate to the project directory

```bash
cd Vehicle-Detection-and-Counting
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

For Windows:

```bash
.venv\Scripts\activate
```

### 5. Install the required libraries

```bash
pip install ultralytics opencv-python streamlit numpy
```

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

The YOLOv8s pretrained weights can be downloaded automatically by Ultralytics if they are not already available locally.

## How It Works

1. The user uploads a traffic video through the Streamlit interface.
2. OpenCV reads the video frame by frame.
3. YOLOv8 detects vehicles and identifies their classes.
4. ByteTrack assigns tracking IDs to detected vehicles.
5. Unique tracking IDs are stored in separate sets for each vehicle category.
6. The application calculates the total and category-wise vehicle counts.
7. Bounding boxes, class labels, and tracking IDs are displayed on processed frames.
8. The processed video and final traffic analysis are presented to the user.

## Limitations

- The pretrained COCO model does not have a dedicated auto-rickshaw class. Auto-rickshaws may therefore be misclassified.
- Detection accuracy can vary depending on lighting, camera angle, distance, and video quality.
- Processing speed depends on the available hardware and model configuration.
- Counts are based on unique tracking IDs. If the tracker loses an object and assigns it a new ID, the same physical vehicle may be counted more than once.

## Future Improvements

- Fine-tune YOLO using an Indian traffic dataset with an auto-rickshaw category.
- Improve detection accuracy for small and distant vehicles.
- Optimize inference speed.
- Add traffic density analysis.
- Add vehicle counting across a predefined virtual line.
- Generate more detailed traffic analysis reports.

## Author

**Anand**

GitHub: [AnandP-tech](https://github.com/AnandP-tech)
