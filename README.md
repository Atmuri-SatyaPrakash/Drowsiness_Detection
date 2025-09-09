# 😴Drowsiness Detection System

A real-time drowsiness detection system 🚗💤 built using **OpenCV**, **dlib**, and **Python**.  
The system monitors **eye closure** and **yawning** to alert the driver and help prevent accidents.  

It uses **facial landmark detection** to track eye aspect ratio (EAR) and mouth opening to determine signs of drowsiness.  
When prolonged eye closure or frequent yawning is detected, the system triggers an **alert sound 🔔** to wake the driver.  

This project demonstrates the application of **computer vision**, **machine learning**, and **human safety technology** in real-time.  

---

## ⚙️**Features**

- **Eye Closure Detection**  
  Detects if eyes are closed for an extended period.  
  - First closure alarm: 10 seconds  
  - Successive closures alarm: 5 seconds  

- **Yawn Detection**  
  Counts yawns based on mouth opening duration.  
  - Yawn counted if mouth is open for 3 seconds or more  
  - Alerts when yawn count reaches 5  

- **Real-time Alerts**  
  Plays an alarm sound and displays persistent warnings on the screen.

---

## ⚡**Technology Stack**

- **Python 3.10**  
- **OpenCV** – Real-time computer vision  
- **dlib** – Facial landmark detection  
- **pygame** – Alarm sound playback  
- **scipy** – Euclidean distance calculation

---

## 💻**Installation**

1. Clone the repository:
    ```bash
    git clone https://github.com/Atmuri-SatyaPrakash/Drowsiness_Detection.git
    cd Drowsiness_Detection
    ```

2. Install required packages:
    ```bash
    pip install opencv-python dlib imutils pygame scipy
    ```

3. Track `.dat` file with Git LFS (if not already):
    ```bash
    git lfs install
    git lfs track "*.dat"
    ```

4. Download the pre-trained shape predictor:
   - `shape_predictor_68_face_landmarks.dat`  

---

## 📌**Usage**

```bash
python drowsiness_detection.py
```

- Open your webcam.
- The system will detect your eyes and mouth in real-time.
- Alarms and warnings will trigger based on eye closure and yawning patterns.

---

## 📝**Notes**

- Ensure proper lighting for accurate detection.
- Large files like .dat are tracked using Git LFS.

---
