# 🛣️ Automated Road Surface Damage Detection System

An automated road inspection platform that replaces subjective, manual street surveys with computer vision and deep learning analytics. The system processes road surface images to detect, isolate, and classify defects—such as potholes and cracks—and calculates precise mathematical damage percentages for municipal maintenance planning.

---

## 📌 Features

- **Dual Data Ingestion:** Supports targeted manual image uploads from mobile devices alongside continuous video stream processing from field inspection vehicles.
- **Unified Area Analysis:** Standardizes the region of interest (ROI) to focus strictly on the drivable lane surface, eliminating background noise like skies and oncoming traffic.
- **Computer Vision Analytics:** Employs image segmentation and edge detection to calculate accurate pixel-ratio damage percentages.
- **Deep Learning Object Detection:** Uses YOLO to locate, frame, and classify specific road anomaly types (potholes, alligator cracks, longitudinal cracks) in real time.
- **Centralized Management:** RESTful backend that logs processing results directly to a MySQL database and updates a live administrative dashboard with prioritized repair lists.

---

## 🛠️ Tech Stack & Algorithms

- **Backend Framework:** Python / Flask (RESTful APIs & routing)
- **Database:** MySQL
- **Computer Vision Core:** OpenCV & NumPy
  - **Otsu's Thresholding:** Region-based binary image segmentation
  - **Canny Edge Detection:** Feature extraction and boundary identification
  - **Morphological Closing:** Structural dilation and erosion for merging broken defect pixels
- **Deep Learning Model:** YOLO (You Only Look Once) for real-time defect classification

---

## 📐 System Architecture & Workflow
[ Field Camera / Mobile Upload ]
│
▼
[ Unified Area Analysis ]  ──► (Crops & standardizes ROI to road surface)
│
▼
[ OpenCV / YOLO Engine ]  ──► (Calculates damage % & isolates defect contours)
│
▼
[ Flask Backend API ]    ──► (Routes metadata & processes requests)
│
▼
[ MySQL Database ]       ──► (Stores inspection logs & damage metrics)
│
▼
[ Admin Dashboard UI ]    ──► (Displays maps, scorecards & priority lists)

Create and Activate a Virtual Environment:Bashpython -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
Install Dependencies:Bashpip install -r requirements.txt
Database Configuration:Create a MySQL database (e.g., road_inspection_db).Import the schema file provided in /database/schema.sql.Create a .env file in the project root with your database credentials:Code snippetDB_HOST=localhost
DB_USER=root
DB_PASSWORD=your_password
DB_NAME=road_inspection_db
FLASK_SECRET_KEY=your_secret_key
Run the Flask Application:Bashpython app.py
The backend service will be available at http://127.0.0.1:5000/.🔌 REST API ReferenceEndpointMethodDescription/api/v1/analyzePOSTUpload a road image for OpenCV damage percentage calculation/api/v1/detectPOSTProcess image through YOLO model for defect classification/api/v1/inspectionsGETFetch all logged inspection records from database/api/v1/inspections/<id>GETFetch detailed metrics for a specific road segment inspection
