# Short Technical Review: Related FPV Car Simulations

## Main Options
- **Custom 2D / OpenCV FPV Simulator (`src/sim_fpv.py`)**: Very fast, zero heavy dependencies, runs on any student laptop, and directly outputs raw video, overlay video, and CSV logs matching the physical car pipeline.
- **3D Robotics Engines (Unity / Webots / Gazebo)**: Closer to full 3D lighting and physics realism, but significantly heavier to install, configure, and maintain for non-CS students (violates KISS).
- **Real-Video Replay (`src/video_runner.py`)**: Ideal for validating vision segmentation, overlay rendering, and CSV logging on real FPV footage (`data/4.mp4`), though open-loop (no closed-loop steering feedback).

## Recommended Choice for Ex4
Start with a lightweight local Python/OpenCV 2D FPV simulator (`src/sim_fpv.py`) that models variable track curvature and low-angle perspective, then validate on recorded FPV videos (`src/video_runner.py`) before running on the physical RC car (`src/live_runner.py`).
