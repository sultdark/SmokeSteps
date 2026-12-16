# SmokeSteps

> **Works without an internet connection or subscription.**
> All processing runs locally on your computer. Internet access is needed only for initial setup of this source edition.

![SmokeSteps logo — Small steps. Less smoke.](assets/smokesteps-logo.png)

### Understand your patterns. Work toward smoking less each day.

A local desktop research prototype that uses a webcam to monitor smoking-related gestures, review session history, and explore patterns over time. It supports experimental workflows for **tobacco cigarettes and cannabis (weed) joints**, including linking repeated sessions to the same registered joint.

> **Research purpose:** This project is intended for research and experimentation into smoking awareness, with the goal of helping users reduce how much they smoke each day. It does not encourage or promote smoking or cannabis use. Its effectiveness in reducing smoking has not been evaluated.

**Version 0.2 · Experimental prototype · Windows · Python 3.12 · Local processing**

[Quick start](#quick-start) · [Screenshots](#screenshots) · [Joint tracking](#cannabis-weed--joint-tracking) · [Privacy](#privacy--storage) · [Validation](VALIDATION.md)

## Screenshots

*The interface previews show the prototype's original Smoking Monitor name.*

### Activity dashboard

Review possible and calibrated sessions, observed hours, and daily activity.

![Smoking Monitor dashboard showing demonstration session counts and daily activity](Preview_Dashboard_Demo.png)

*Preview uses demonstration data; the camera is off.*

### Individual joint tracking

Register persistent IDs, associate sessions, and review estimated remaining length.

![Experimental joint-tracking interface with registration, session linking, and CSV export controls](Preview_Joint_Tracking.png)

*Interface preview before camera setup and joint registration.*

## Features

| Feature | What it provides |
| --- | --- |
| Webcam monitoring | Live analysis of smoking-related hand-to-mouth gestures. |
| Personal calibration | Record examples to adapt gesture classification to your setup. |
| Activity history | Review possible and calibrated sessions and daily patterns. |
| Persistent joint IDs | Associate repeated sessions with the same registered item across days. |
| Three resting areas | Experimental presence, pickup, and return tracking on fixed surfaces. |
| One or two cameras | Use the main camera or a separate USB camera for resting-area tracking. |
| Reports and exports | Export HTML reports and joint history as CSV. |
| Privacy controls | Optional main-camera video recording, retention settings, and local deletion. |

## Quick start

### Requirements

- **Windows x86-64** and **Python 3.12, 64-bit**, including Tcl/Tk and the Python launcher.
- A laptop webcam or USB camera for live monitoring.
- Internet access for the initial dependency installation. Normal application use runs locally without an internet connection or subscription.

### Install and launch

1. Download this repository using **Code → Download ZIP**, then extract it.
2. Run **Setup_Windows.bat** and wait for setup to finish.
3. Run **Start_Windows.bat** to open the application.

To explore the dashboard with demonstration data, run **Demo_Windows.bat** after setup.

This repository contains the **small source edition**. Python and dependencies are installed separately; the large offline dependency bundle is not included.

### First camera session

Start the camera, sit within view, and open **Personal calibration**. Record the requested examples using an **unlit** cigarette or joint. Review session history and correct item associations when necessary.

See [START_HERE.txt](START_HERE.txt) for detailed setup, upgrade, camera, and storage instructions.

## Cannabis (weed) & joint tracking

The experimental joint-tracking workflow supports items that are used over multiple sessions. Register a joint once to assign an ID such as **J0001**; later sessions can be associated with that same ID.

1. Open **Session history → Joint tracking**.
2. Select a resting area and capture its empty background.
3. Place a single joint on the surface, remove your hand, and choose **Register new joint**.
4. Return the same item to the same area between sessions. Stable pickup and return events can produce inferred session links.
5. Review and correct associations, then choose **Mark finished** when the item is finished or retired.

For example, three sessions linked to J0001 represent **one unique linked joint ID** that day. Resuming it tomorrow preserves its identity, and it can appear in both days' usage.

The camera **does not distinguish cannabis from tobacco or identify a substance chemically**. Remaining length is estimated relative to the object when registered; it does not measure grams, THC, dose, or inhaled consumption.

## Understanding the results

| Measure | Interpretation |
| --- | --- |
| Sessions | Estimates of smoking-related activity, rather than a count of cigarettes or joints consumed. |
| Calibrated sessions | Activity classified using personal calibration; this does not independently confirm smoking. |
| Unique linked IDs | Registered items associated with sessions, with inferred and user-confirmed links reported separately. |
| Observed hours | Camera coverage; activity outside that coverage is unknown. |
| Finished items | Items the user marks as finished or retired. |

Daily patterns may support reflection and reduction goals, but incomplete camera coverage and detection errors can affect comparisons. The application has not been shown to reduce smoking or measure total daily consumption accurately.

## Privacy & storage

Camera processing and history stay on your computer. Video recording is **off by default**.

- On Windows, application data uses **%LOCALAPPDATA%\SmokingMonitor**, with history stored in SQLite.
- Optional recording applies to the main camera. The additional resting-area camera is processed live without video retention in this version.
- Empty-area backgrounds and appearance features are saved alongside item IDs and events until deleted through the tracking window.
- Exported reports and CSV files are separate copies; automatic cleanup does not remove them.

## Research status & limitations

Version 0.2 is an **experimental research prototype**. Operation depends on camera positioning, lighting, calibration, and fixed, contrasting resting surfaces. Shadows, hands, ash, occlusion, and similar-looking replacements can confuse tracking.

Background capture, initial registration, finished status, and ambiguous corrections require user input. Fully automatic identity tracking during unrestricted movement is not available. Flame detection, reliable re-identification after an item leaves view, and weight-sensor integration are not implemented. No specialized pretrained cigarette or joint detector is bundled.

This software is not a validated smoking-cessation intervention or a clinical measurement tool.

## Development & validation

After setup, run:

~~~bat
.venv\Scripts\python.exe check_install.py
.venv\Scripts\python.exe -m unittest -v test_system test_joints
~~~

**23 automated tests passed on Python 3.12 / Linux** during development. Tests cover session logic, storage, exports, privacy controls, and experimental joint tracking with synthetic frames. Physical Windows webcams and real-world smoking or joint-recognition accuracy have not been independently validated. See [VALIDATION.md](VALIDATION.md).

| Module | Responsibility |
| --- | --- |
| app.py | Desktop dashboard, controls, and reports |
| vision.py | Camera processing and gesture features |
| engine.py | Session detection |
| storage.py | Local history and persistence |
| joints.py | Experimental object tracking and associations |
| joint_ui.py | Registration, tracking controls, and corrections |

Dependencies are pinned in [requirements-windows-lock.txt](requirements-windows-lock.txt). MediaPipe 0.10.21 supplies the legacy face and hand model assets used by this version.

## Feedback

Report bugs or suggest improvements through [GitHub Issues](https://github.com/sultdark/Smoking-Monitor/issues). Include your Windows version, Python version, camera setup, and steps to reproduce the issue. Remove personal history and recordings from anything you share.
