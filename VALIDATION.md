# Validation of v0.2

Development testing used Python 3.12 on Linux. All 23 automated tests passed, including the previous 15 tests and eight new joint-tracking tests.

New tests cover empty-area segmentation, elongated-object detection, shortened-object geometry, occlusion rejection, repeated sessions using one persistent ID across days, pickup/return inference, user correction precedence, stale-pickup rejection, explicit finished status, export, database reload and deletion. Visual geometry uses synthetic test frames. These tests establish software behavior, with no claim of real-world joint-recognition accuracy.

The native dashboard and new joint-tracking window rendered in a virtual X display. Windows dependency wheels were resolved for Python 3.12 x86-64 during v0.1 development. Those same pinned dependencies are used here.

Physical Windows webcams, the recommended Logitech MX Brio, actual smoking, real objects under changing lighting, two real cameras and long-term tracking have not been tested. Flame detection, robust appearance re-identification and weight-sensor integration are not implemented. Local calibration holdout results do not replace independent detection evaluation.
