"""Train face encodings from images stored in the dataset folder."""

import logging
import os
import pickle
import sys

import cv2
import face_recognition
from imutils import paths

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ENCODINGS_FILE = os.path.join(BASE_DIR, "encodings.pickle")


def train(dataset_dir=DATASET_DIR, output_path=ENCODINGS_FILE):
    """Build face encodings from images under dataset_dir and save to output_path."""
    if not os.path.isdir(dataset_dir):
        logger.error("Dataset directory not found: %s", dataset_dir)
        return 1

    image_paths = list(paths.list_images(dataset_dir))
    if not image_paths:
        logger.error("No images found in %s", dataset_dir)
        return 1

    known_encodings = []
    known_names = []
    skipped_images = 0

    logger.info("Processing %d image(s)...", len(image_paths))

    for index, image_path in enumerate(image_paths, start=1):
        logger.info("Processing image %d/%d: %s", index, len(image_paths), image_path)
        name = os.path.basename(os.path.dirname(image_path))

        image = cv2.imread(image_path)
        if image is None:
            logger.warning("Could not read image, skipping: %s", image_path)
            skipped_images += 1
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")
        encodings = face_recognition.face_encodings(rgb, boxes)

        if not encodings:
            logger.warning("No face found in image, skipping: %s", image_path)
            skipped_images += 1
            continue

        for encoding in encodings:
            known_encodings.append(encoding)
            known_names.append(name)

    if not known_encodings:
        logger.error("No face encodings were generated. Check your dataset images.")
        return 1

    data = {"encodings": known_encodings, "name": known_names}

    try:
        with open(output_path, "wb") as file:
            pickle.dump(data, file)
    except OSError as exc:
        logger.error("Failed to write encodings file: %s", exc)
        return 1

    logger.info(
        "Saved %d encoding(s) for %d unique person(s) to %s",
        len(known_encodings),
        len(set(known_names)),
        output_path,
    )
    if skipped_images:
        logger.warning("Skipped %d image(s) due to read or detection errors.", skipped_images)
    return 0


if __name__ == "__main__":
    sys.exit(train())
