"""Verify native imports and bundled model inference without using a camera."""
import sys

if sys.version_info[:2] not in ((3,11),(3,12)):
    raise SystemExit('Use Python 3.11 or 3.12 (64 bit).')
import app  # Installs the runtime socket guard before third-party imports.
import tkinter
import cv2
import numpy as np
from vision import Vision

v = Vision()
try:
    features, near, overlay = v.extract(np.zeros((480,640,3),dtype=np.uint8))
    assert features is None and near is None
finally:
    v.close()
print('OK: native imports, bundled local vision models, blank-frame inference, offline guard.')
print('Camera availability is checked when you press Start camera.')
