# Tennis/Volleyball Analysis

## Introduction
This project analyzes tennis or volleyball players in a video to measure their speed, ball shot speed, and number of shots. The system uses state-of-the-art computer vision techniques including:
- **YOLO v8** for player detection
- **Fine-tuned YOLO v5** for ball detection
- **ResNet50-based CNN** for court keypoint extraction
- **Advanced tracking algorithms** for player and ball movement analysis

This project is perfect for polishing your machine learning and computer vision skills, with applications in sports analytics and performance tracking.

## Features
- Real-time player detection and tracking
- Ball detection and trajectory analysis
- Court keypoint detection and perspective transformation
- Mini-court visualization showing player positions
- Player statistics including:
  - Player speed (km/h)
  - Ball shot speed (km/h)
  - Number of shots per player
  - Average speeds

## Output Videos
Here is a screenshot from one of the output videos:

![Screenshot](output_videos/screenshot.jpeg)

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Git

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd volleyball_analysis
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download trained models**

   Download the following models and place them in the `models/` directory:

   - **Ball detection model (YOLO v5)**: [Download here](https://drive.google.com/file/d/1UZwiG1jkWgce9lNhxJ2L0NVjX1vGM05U/view?usp=sharing)
     - Save as: `models/yolo5_last.pt`

   - **Court keypoints model (ResNet50)**: [Download here](https://drive.google.com/file/d/1QrTOF1ToQ4plsSZbkBs3zOLkVt3MBlta/view?usp=sharing)
     - Save as: `models/keypoints_model.pth`

5. **Prepare your input video**

   Place your video file in the `input_videos/` directory, or use the provided sample video.

## Usage

### Basic Usage
Run the analysis with default settings:
```bash
python main.py
```

### Command-line Options
Customize the analysis with command-line arguments:

```bash
python main.py --input path/to/video.mp4 --output path/to/output.avi
```

**Available arguments:**
- `--input, -i`: Path to input video file (default: `input_videos/input_video.mp4`)
- `--output, -o`: Path to output video file (default: `output_videos/output_video.avi`)
- `--ball-model`: Path to ball detection model (default: `models/yolo5_last.pt`)
- `--court-model`: Path to court keypoints model (default: `models/keypoints_model.pth`)
- `--player-stub`: Path to player detection cache file (default: `tracker_stubs/player_detections.pkl`)
- `--ball-stub`: Path to ball detection cache file (default: `tracker_stubs/ball_detections.pkl`)
- `--use-stub`: Use cached detections if available (default: enabled)
- `--no-stub`: Ignore cached detections and recompute

### Examples

Process a custom video:
```bash
python main.py --input my_tennis_match.mp4 --output analyzed_match.avi
```

Force recomputation without using cache:
```bash
python main.py --no-stub
```

## Configuration

You can customize various parameters by editing `config.yaml`:
- Video settings (frame rate, paths)
- Model paths
- Detection thresholds
- Player height for distance calculations
- Visualization options

## Models Used

### Pre-trained Models
1. **YOLOv8x** - Player detection (automatically downloaded by ultralytics)
2. **YOLOv5 (Fine-tuned)** - Tennis/volleyball ball detection
3. **ResNet50-based CNN** - Court keypoint extraction (14 keypoints)

### Model Downloads
- **Trained YOLO v5 ball detector**: [Download](https://drive.google.com/file/d/1UZwiG1jkWgce9lNhxJ2L0NVjX1vGM05U/view?usp=sharing)
- **Trained court keypoint model**: [Download](https://drive.google.com/file/d/1QrTOF1ToQ4plsSZbkBs3zOLkVt3MBlta/view?usp=sharing)

## Training Your Own Models

Training notebooks are provided in the `training/` directory:
- **Tennis ball detector with YOLO**: `training/tennis_ball_detector_training.ipynb`
- **Tennis court keypoints with PyTorch**: `training/tennis_court_keypoints_training.ipynb`

## Project Structure

```
volleyball_analysis/
├── main.py                     # Main entry point
├── config.yaml                 # Configuration file
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── constants/                  # Court dimensions and constants
├── trackers/                   # Player and ball tracking
├── court_line_detector/        # Court keypoint detection
├── mini_court/                 # Mini court visualization
├── utils/                      # Utility functions
├── models/                     # Pre-trained models (download separately)
├── input_videos/              # Input video files
├── output_videos/             # Generated output videos
├── tracker_stubs/             # Cached detection results
└── training/                  # Model training notebooks
```

## Requirements

### Python Version
- Python 3.8 or higher

### Core Dependencies
- **torch** >= 2.0.0 - Deep learning framework
- **torchvision** >= 0.15.0 - Computer vision models
- **ultralytics** >= 8.0.0 - YOLO implementation
- **opencv-python** >= 4.8.0 - Video processing
- **pandas** >= 2.0.0 - Data manipulation
- **numpy** >= 1.24.0 - Numerical computing
- **PyYAML** >= 6.0 - Configuration file parsing

See `requirements.txt` for full list.

## Troubleshooting

### Common Issues

1. **Model files not found**
   - Ensure you've downloaded both model files from the links above
   - Check that files are placed in the `models/` directory with correct names

2. **Video not loading**
   - Verify the video file path is correct
   - Ensure the video format is supported by OpenCV (mp4, avi, mov, etc.)

3. **Memory errors**
   - Try processing shorter videos or reducing frame rate
   - Close other memory-intensive applications

4. **Slow processing**
   - Use `--use-stub` to cache detections for faster re-runs
   - Consider using a GPU for faster inference

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open-source and available for educational purposes.

## Acknowledgments

This project uses several open-source libraries and pre-trained models from the computer vision community.
