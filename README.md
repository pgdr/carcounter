# Parking Counter

This script downloads the Tysnes webcam image, counts cars with
Ultralytics YOLO, and stores each unique image and result in SQLite.
Install the dependencies with

```bash
pip install requests pillow ultralytics
```

Run the script with `python3 parking_counter.py`.

It prints the car count and UTC timestamp separated by a tab.
