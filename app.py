"""Streamlit face recognition application for authorized/unauthorized detection."""

import logging
import os
import pickle
import time
from datetime import datetime

import cv2
import face_recognition
import imutils
import numpy as np
import pandas as pd
import sounddevice as sd
import streamlit as st
from scipy.io.wavfile import write as wavwrite

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENCODINGS_FILE = os.path.join(BASE_DIR, "encodings.pickle")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
RECORDS_FILE = os.path.join(BASE_DIR, "records.xlsx")
CAM_WIDTH = 640
CAM_HEIGHT = 480
AUDIO_FS = 16000
AUDIO_SECONDS = 10

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_encodings(path=ENCODINGS_FILE):
    """Load serialized face encodings from disk."""
    if not os.path.exists(path):
        st.error(
            f"Encodings file not found: {path}. "
            "Run your training script (train_model.py) first."
        )
        return None
    try:
        with open(path, "rb") as file:
            data = pickle.load(file)
    except (OSError, pickle.UnpicklingError) as exc:
        logger.exception("Failed to load encodings from %s", path)
        st.error(f"Could not load encodings file: {exc}")
        return None

    if not isinstance(data, dict) or "encodings" not in data or "name" not in data:
        st.error("Encodings file is invalid. Retrain the model with train_model.py.")
        return None
    return data


def append_record(status, image_path, audio_path=""):
    """Append an attendance/event record to the Excel log."""
    columns = ["s.no", "status", "date", "time", "image_path", "audio_path"]
    now = datetime.now()
    row = {
        "s.no": None,
        "status": status,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "image_path": image_path,
        "audio_path": audio_path,
    }

    if os.path.exists(RECORDS_FILE):
        try:
            dataframe = pd.read_excel(RECORDS_FILE, engine="openpyxl")
        except Exception as exc:
            logger.exception("Failed to read records file")
            st.error(f"Could not read records file: {exc}")
            return
    else:
        dataframe = pd.DataFrame(columns=columns)

    row["s.no"] = len(dataframe) + 1
    dataframe = pd.concat([dataframe, pd.DataFrame([row])], ignore_index=True)
    dataframe = dataframe[columns]

    try:
        dataframe.to_excel(RECORDS_FILE, index=False, engine="openpyxl")
    except Exception as exc:
        logger.exception("Failed to write records file")
        st.error(f"Could not save record: {exc}")


def record_audio(filename, seconds=AUDIO_SECONDS, fs=AUDIO_FS):
    """Record audio from the default input device and save as WAV."""
    try:
        sd.default.samplerate = fs
        sd.default.channels = 1
        st.info(f"Recording audio for {seconds} seconds...")
        audio = sd.rec(int(seconds * fs))
        sd.wait()
        wavwrite(filename, fs, audio)
        st.success(f"Saved audio: {filename}")
        return True
    except Exception as exc:
        logger.exception("Audio recording failed")
        st.error(f"Audio recording failed: {exc}")
        return False


def save_frame_image(frame, prefix="unknown"):
    """Save a camera frame to the output directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{timestamp}.jpg"
    path = os.path.join(OUTPUT_DIR, filename)
    if not cv2.imwrite(path, frame):
        logger.error("Failed to write image to %s", path)
        st.error(f"Failed to save snapshot: {path}")
    return path


st.set_page_config(page_title="Face Auth Detection", layout="wide")
st.title(
    "SENTRIFUSION: EDGE AI FOR MULTIMODAL THREAT DETECTION IN CYBER PHYSICAL ENVIRONMENTS "
)

menu = st.sidebar.radio("Navigation", ["Home", "Detection", "Results"])

if menu == "Home":
    st.header(
        "SENTRIFUSION: EDGE AI FOR MULTIMODAL THREAT DETECTION IN CYBER PHYSICAL ENVIRONMENTS "
    )
    st.markdown(
        """
        SentriFusion is a real-time security system designed to automatically detect potential threats in public or private environments using both video and audio intelligence. Instead of relying only on cameras, the system uses multimodal sensing to ensure accurate monitoring and reduce false alarms.

🧠 What This System Does
    ->> SentriFusion continuously analyzes the surroundings by:
        -> Detecting suspicious objects such as weapons through live video
        -> Identifying danger-related sounds such as screams or alarms
        -> Combining both results to make a reliable threat decision
        -> Responding automatically when a threat is detected
        -> This approach allows the system to react even if one of the signals (audio or visual) fails or is unclear.

🎥 Visual Threat Monitoring
    ->> The camera feed is processed using lightweight object-detection AI models:
        -> Frames are analyzed in real-time
        -> Dangerous objects like knives or guns are localized
        -> Confidence score determines the severity of the visual threat
        -> This enables early detection before unwanted physical actions occur.

🎙️ Audio Threat Monitoring
    ->> The connected microphone listens for:
        -> Human screams
        -> Emergency alarms
        -> High-alert environmental noises
        -> Special MFCC-based audio classification allows detection even when the threat is out of camera range.

🔔 Intelligent Response Mechanism
    ->> If a threat is identified by the system:
        -> A loud alarm can be triggered onsite
        -> Mobile and email alerts are sent instantly to concerned authorities
        -> The event details are stored in the cloud backend for review and evidence
        -> This ensures quick human intervention with documented proof.

🧾 Real-Time Monitoring Dashboard
    ->> All system activity is logged and made visible on a live dashboard:
        -> Time-stamped threat alerts
        -> Captured threat snapshots
        -> Audio event previews
        -> Status of the surveillance environment
        -> Security personnel can review, analyze, and respond efficiently.

🎯 Purpose of the System

    ->> SentriFusion is designed for:
        -> Public spaces (railway stations, malls, campuses)
        -> Smart building security and restricted areas
        -> Automation-based surveillance
        -> Low-latency edge computing environments where cloud access is not dependable

    ->> By combining multimodal sensing, on-device AI processing, and instant alerting, SentriFusion delivers high-reliability protection against real-world threats.
        """
    )

elif menu == "Detection":
    st.header("Detection")

    enc_data = load_encodings()
    if enc_data is None:
        st.stop()

    start_btn = st.button("Start Camera")
    stop_btn = st.button("Stop Camera")

    if "running" not in st.session_state:
        st.session_state.running = False

    if start_btn:
        st.session_state.running = True

    if stop_btn:
        st.session_state.running = False

    placeholder = st.empty()
    info_box = st.empty()

    cap = None
    try:
        if st.session_state.running:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

        frame_count = 0

        while st.session_state.running:
            if cap is None or not cap.isOpened():
                info_box.error("Unable to open camera.")
                st.session_state.running = False
                break

            ret, frame = cap.read()
            if not ret:
                info_box.error("Failed to read from camera.")
                st.session_state.running = False
                break

            frame_count += 1
            if frame_count % 3 != 0:
                placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            small_frame = imutils.resize(rgb_frame, width=300)

            boxes = face_recognition.face_locations(small_frame)
            encodings = face_recognition.face_encodings(small_frame, boxes)
            names = []

            for encoding in encodings:
                matches = face_recognition.compare_faces(
                    enc_data["encodings"], encoding, tolerance=0.5
                )
                name = "Unknown"
                if True in matches:
                    matched_idxs = [i for (i, matched) in enumerate(matches) if matched]
                    counts = {}
                    for idx in matched_idxs:
                        person = enc_data["name"][idx]
                        counts[person] = counts.get(person, 0) + 1
                    name = max(counts, key=counts.get)
                names.append(name)

            h_small, w_small = small_frame.shape[:2]
            h_full, w_full = frame.shape[:2]
            scale_x = w_full / w_small
            scale_y = h_full / h_small

            detected_unauthorized = False
            detected_authorized_names = []

            for ((top, right, bottom, left), name) in zip(boxes, names):
                top = int(top * scale_y)
                right = int(right * scale_x)
                bottom = int(bottom * scale_y)
                left = int(left * scale_x)
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(
                    frame,
                    name,
                    (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                )

                if name == "Unknown":
                    detected_unauthorized = True
                else:
                    detected_authorized_names.append(name)

            placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

            if detected_unauthorized:
                info_box.warning(
                    "Unauthorized person detected! Taking snapshot, recording audio and logging."
                )
                img_path = save_frame_image(frame, prefix="unknown")
                audio_fname = os.path.splitext(os.path.basename(img_path))[0] + ".wav"
                audio_path = os.path.join(OUTPUT_DIR, audio_fname)
                record_audio(audio_path, seconds=AUDIO_SECONDS)
                append_record(
                    status="Unauthorized",
                    image_path=img_path,
                    audio_path=audio_path,
                )
                st.success("Logged unauthorized event.")
                time.sleep(1)
            elif detected_authorized_names:
                info_box.info(
                    f"Authorized detected: {', '.join(set(detected_authorized_names))}"
                )
            else:
                info_box.info("No faces detected.")

            time.sleep(0.05)

            if not st.session_state.running:
                break

    except Exception as exc:
        logger.exception("Detection loop failed")
        st.error(f"Detection error: {exc}")
    finally:
        if cap is not None:
            cap.release()
        placeholder.empty()
        info_box.empty()
        st.session_state.running = False

elif menu == "Results":
    st.header("Results / Logged Events")
    if os.path.exists(RECORDS_FILE):
        try:
            df = pd.read_excel(RECORDS_FILE, engine="openpyxl")
        except Exception as exc:
            logger.exception("Failed to read records file")
            st.error(f"Could not read records file: {exc}")
            st.stop()

        if "name" in df.columns:
            df = df.drop(columns=["name"])

        st.dataframe(df)
        st.markdown("### Event Snapshots")
        cols = st.columns(4)
        for i, row in df.iterrows():
            col = cols[i % 4]
            img_path = row.get("image_path", "")
            col.write(f"**{int(row['s.no'])}. {row['status']}**")
            if isinstance(img_path, str) and img_path and os.path.exists(img_path):
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    col.image(img, use_column_width=True)
                else:
                    col.write("Image file could not be loaded")
            else:
                col.write("No image")
            audio_path = row.get("audio_path", "")
            if isinstance(audio_path, str) and audio_path and os.path.exists(audio_path):
                with open(audio_path, "rb") as audio_file:
                    col.audio(audio_file.read(), format="audio/wav")
    else:
        st.info(
            "No records found. Unauthorized events will be logged to records.xlsx "
            "when detection runs."
        )
