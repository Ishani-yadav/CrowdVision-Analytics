# CrowdVision Analytics
### AI-Powered Pedestrian Detection, Multi-Object Tracking & Movement Analytics

CrowdVision Analytics is a computer vision project designed to detect and track pedestrians in video footage and generate movement-related analytics.

The system combines YOLO pose detection, ByteTrack multi-object tracking, ID association, event logging, and an interactive analytics dashboard.

## Demo Video



https://github.com/user-attachments/assets/ca9723fa-3ef9-4e49-9598-fd9886ad1c12



## Project Overview

The project processes video frames to detect pedestrians, maintain tracking IDs, analyze movement, and record relevant events.

It also provides a dashboard for exploring tracking results and visualizing pedestrian activity.

## Key Features

- **Pedestrian Detection:** Detects people in video footage using YOLO11m-Pose.
- **Multi-Object Tracking:** Uses ByteTrack to track detected pedestrians across frames.
- **ID Association:** Uses motion and appearance information to associate track IDs across temporary tracking interruptions.
- **Movement Analytics:** Extracts movement-related information from tracked objects.
- **Event Logging:** Stores tracking and activity events in structured CSV and JSON formats.
- **Interactive Dashboard:** Explores tracking results and analytics through a Streamlit dashboard.
- **Zone Analytics:** Supports analysis of pedestrian activity across configured zones.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Computer Vision | OpenCV |
| Object Detection | YOLO11m-Pose |
| Object Tracking | ByteTrack |
| Machine Learning | PyTorch |
| Data Processing | Pandas, NumPy |
| Dashboard | Streamlit, Plotly |
| Visualization | HTML, CSS, JavaScript |
| Configuration | YAML |
| Testing | Pytest |

## System Architecture

```text
Input Video
    |
    v
Video Frame Processing
    |
    v
YOLO11m-Pose Detection
    |
    v
ByteTrack Multi-Object Tracking
    |
    v
Track ID Association
    |
    v
Movement and Activity Analysis
    |
    v
Event Logging (CSV / JSON)
    |
    v
Interactive Analytics Dashboard
```

## Project Structure

```text
CrowdVision-Analytics/
|
├── assets/
│   └── crowdvision_demo.mp4
|
├── dashboard/
│   ├── app.py
│   ├── data.js
│   └── index.html
|
├── input/
|
├── modules/
│   ├── actions.py
│   ├── id_stitcher.py
│   ├── logger.py
│   ├── motion.py
│   ├── overlay.py
│   ├── tracker.py
│   └── zones.py
|
├── output/
|
├── tests/
│   └── test_logic.py
|
├── tools/
├── main.py
├── config.yaml
├── bytetrack_custom.yaml
├── check_environment.py
└── requirements.txt
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Ishani-yadav/CrowdVision-Analytics.git
cd CrowdVision-Analytics
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the YOLO model weights

Place the `yolo11m-pose.pt` model weights in the project root directory.

The model weights are not included in this repository.

### 5. Add an input video

Place your video inside the `input/` directory.

For example:

```text
input/test_video.mp4
```

### 6. Run pedestrian tracking

```bash
python main.py --input input/test_video.mp4 --output output/test_video_tracked.mp4
```

### 7. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

## Configuration

The project uses YAML configuration files:

- `config.yaml` – Model and processing configuration.
- `bytetrack_custom.yaml` – ByteTrack tracking parameters.

These files allow tracking and processing settings to be adjusted.

## Output

The pipeline can generate:

- Annotated tracking videos.
- Tracking event logs in CSV and JSON.
- Track summaries.
- Dwell and movement-related analytics.

Generated files are stored in the `output/` directory.

## Important Note

Tracking IDs are algorithm-generated identifiers. They represent tracked objects within the video and should not be interpreted as verified real-world identities.

## Future Improvements

- Improve tracking consistency in crowded scenes.
- Enhance pedestrian re-identification.
- Add real-time video analytics.
- Expand zone-based movement insights.
- Improve dashboard reporting and visualization.

## Author

**Ishani Yadav**

Computer Science & Engineering | AI & Machine Learning | Computer Vision | Full Stack Development

GitHub: [Ishani-yadav](https://github.com/Ishani-yadav)

---

If you find this project interesting, consider giving the repository a ⭐.
