#!/usr/bin/env python3

import hashlib
import io
import sqlite3
import time
from collections import namedtuple
from contextlib import closing
from datetime import datetime
from pathlib import Path

import requests
from PIL import Image


URL = (
    "https://w165652-www.website.csn9jh7ek.service.one/"
    "tysnesbladet/Vagekai/vagekai.jpg"
)
DATABASE = Path("parking_counts.sqlite3")
MODEL = "yolo26m.pt"
DEVICE = "0"
CLASSES = {"car"}
CONFIDENCE = 0.25
IOU = 0.50
IMAGE_SIZE = 1280
TIMEOUT = 30.0
MAX_IMAGE_BYTES = 25 * 1024 * 1024

CarCount = namedtuple(
    "CarCount",
    "image_sha256 computed_at_utc"
    "car_count source_url"
    "image_mime_type image_width image_height image_bytes"
    "model_name confidence iou_threshold image_size"
    "counted_classes ",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS car_counts (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    image_sha256        TEXT NOT NULL UNIQUE,
    computed_at_utc     TEXT NOT NULL,
    car_count           INTEGER NOT NULL CHECK (car_count >= 0),
    source_url          TEXT NOT NULL,
    image_mime_type     TEXT,
    image_width         INTEGER NOT NULL,
    image_height        INTEGER NOT NULL,
    image_bytes         BLOB NOT NULL,
    model_name          TEXT NOT NULL,
    confidence          REAL NOT NULL,
    iou_threshold       REAL NOT NULL,
    image_size          INTEGER NOT NULL,
    counted_classes     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_car_counts_computed_at
    ON car_counts(computed_at_utc);
"""

INSERT_SQL = f"""
INSERT OR IGNORE INTO car_counts (
    {", ".join(CarCount._fields)}
)
VALUES ({", ".join("?" for _ in CarCount._fields)})
"""


def utc_now_iso():
    return datetime.now().isoformat(timespec="seconds")


def initialize_database():
    database = DATABASE.expanduser().resolve()
    database.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(database, timeout=30.0)
    connection.executescript(SCHEMA)
    connection.commit()
    return connection


def download_image():
    headers = {
        "User-Agent": "TysnesParkingCounter/1.0",
        "Accept": "image/*,*/*;q=0.8",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
    }

    chunks = []
    downloaded = 0

    with requests.get(
        URL,
        params={"_": str(time.time_ns())},
        headers=headers,
        timeout=(TIMEOUT, TIMEOUT),
        stream=True,
    ) as response:
        response.raise_for_status()

        for chunk in response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue

            downloaded += len(chunk)
            if downloaded > MAX_IMAGE_BYTES:
                raise ValueError(
                    f"Image exceeds the {MAX_IMAGE_BYTES}-byte limit."
                )

            chunks.append(chunk)

        mime_type = response.headers.get("Content-Type")
        if mime_type:
            mime_type = mime_type.split(";", 1)[0].strip().lower()

    image_bytes = b"".join(chunks)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return image_bytes, image, mime_type


def find_cached_result(connection, image_hash):
    return connection.execute(
        """
        SELECT car_count, computed_at_utc
        FROM car_counts
        WHERE image_sha256 = ?
        """,
        (image_hash,),
    ).fetchone()


def count_objects(image):
    from ultralytics import YOLO

    result = YOLO(MODEL).predict(
        source=image,
        device=DEVICE,
        conf=CONFIDENCE,
        iou=IOU,
        imgsz=IMAGE_SIZE,
        verbose=False,
    )[0]

    if result.boxes is None:
        return 0

    names = result.names
    return sum(
        str(names[int(class_id)]).lower() in CLASSES
        for class_id in result.boxes.cls.detach().cpu().tolist()
    )


def insert_result(connection, row):
    with connection:
        connection.execute(INSERT_SQL, row)


def main():
    with closing(initialize_database()) as connection:
        image_bytes, image, mime_type = download_image()
        image_hash = hashlib.sha256(image_bytes).hexdigest()
        result = find_cached_result(connection, image_hash)

        if result is None:
            row = CarCount(
                image_sha256=image_hash,
                computed_at_utc=utc_now_iso(),
                car_count=count_objects(image),
                source_url=URL,
                image_mime_type=mime_type,
                image_width=image.width,
                image_height=image.height,
                image_bytes=sqlite3.Binary(image_bytes),
                model_name=MODEL,
                confidence=CONFIDENCE,
                iou_threshold=IOU,
                image_size=IMAGE_SIZE,
                counted_classes=",".join(sorted(CLASSES)),
            )
            insert_result(connection, row)
            result = find_cached_result(connection, image_hash)

        print(f"{result[0]}\t{result[1]}")


if __name__ == "__main__":
    main()
