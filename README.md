# Smoking Monitor v0.2

This version adds persistent joint IDs and experimental visual tracking of up to three fixed resting areas. Read **START_HERE.txt** for installation, upgrade, setup, privacy and limitations.

The native offline dashboard, gesture calibration, session detection, local SQLite history, reports, video controls and Windows launchers from v0.1 are included. Session counts are no longer displayed as cigarette totals. Unique linked joint IDs and their inferred/confirmed association methods are reported separately.

New code is in `joints.py` and `joint_ui.py`. It performs foreground segmentation against a user-captured empty background, estimates elongated-object length, compares coarse appearance, debounces presence/removal and stores cross-session associations. It can use the main camera or a separate USB camera. The algorithms are experimental and assume controlled placement. No specialized pretrained cigarette/joint detector is bundled.

Initial background capture, joint registration and finished status require user input. Automatic associations remain inferred. This implements a controlled experiment, with corrections and exports, and does not establish fully automatic identity tracking across unrestricted movement.

Run checks after installation with

```bat
.venv\Scripts\python.exe check_install.py
.venv\Scripts\python.exe -m unittest -v test_system test_joints
```

Python 3.12 on Windows x86-64 is the supported launcher configuration. Dependencies are fixed in `requirements-windows-lock.txt`. All third-party wheel licenses remain inside the unchanged wheels. The MediaPipe version is pinned to 0.10.21 for bundled legacy face/hand model assets. Package information is available at https://pypi.org/project/mediapipe/0.10.21/.
