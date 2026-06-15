import streamlit as st
import cv2
import face_recognition
import imutils
import pickle
import time
import os
from datetime import datetime
import pandas as pd
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as wavwrite

ENCODINGS_FILE = "encodings.pickle"   
OUTPUT_DIR = "output"
RECORDS_FILE = "records.xlsx"
CAM_WIDTH = 640
CAM_HEIGHT = 480
AUDIO_FS = 16000 
AUDIO_SECONDS = 10  

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_encodings(path=ENCODINGS_FILE):
    if not os.path.exists(path):
        st.error(f"Encodings file not found: {path}. Run your training script (train_model.py) first.")
        return None
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data

def append_record(status, image_path, audio_path=""):
    cols = ["s.no", "status", "date", "time", "image_path", "audio_path"]
    now = datetime.now()
    row = {
        "s.no": None,
        "status": status,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "image_path": image_path,
        "audio_path": audio_path
    }
    if os.path.exists(RECORDS_FILE):
        df = pd.read_excel(RECORDS_FILE, engine="openpyxl")
    else:
        df = pd.DataFrame(columns=cols)
    row["s.no"] = len(df) + 1
    df = df.append(row, ignore_index=True)
    df = df[cols]
    df.to_excel(RECORDS_FILE, index=False, engine="openpyxl")

def record_audio(filename, seconds=AUDIO_SECONDS, fs=AUDIO_FS):
    try:
        sd.default.samplerate = fs
        sd.default.channels = 1
        st.info(f"Recording audio for {seconds} seconds...")
        audio = sd.rec(int(seconds * fs))
        sd.wait()  
        wavwrite(filename, fs, audio)
        st.success(f"Saved audio: {filename}")
        return True
    except Exception as e:
        st.error(f"Audio recording failed: {e}")
        return False

def save_frame_image(frame, prefix="unknown"):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{prefix}_{ts}.jpg"
    path = os.path.join(OUTPUT_DIR, fname)
    cv2.imwrite(path, frame)
    return path

st.set_page_config(page_title="Face Auth Detection", layout="wide")
st.title("SENTRIFUSION: EDGE AI FOR MULTIMODAL THREAT DETECTION IN CYBER PHYSICAL ENVIRONMENTS ")

menu = st.sidebar.radio("Navigation", ["Home", "Detection", "Results"])

if menu == "Home":
    st.header("SENTRIFUSION: EDGE AI FOR MULTIMODAL THREAT DETECTION IN CYBER PHYSICAL ENVIRONMENTS ")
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
                matches = face_recognition.compare_faces(enc_data["encodings"], encoding, tolerance=0.5)
                name = "Unknown"
                if True in matches:
                    matchedIdxs = [i for (i, b) in enumerate(matches) if b]
                    counts = {}
                    for i in matchedIdxs:
                        person = enc_data["name"][i]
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
                cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                if name == "Unknown":
                    detected_unauthorized = True
                else:
                    detected_authorized_names.append(name)

            placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

            if detected_unauthorized:
                info_box.warning("Unauthorized person detected! Taking snapshot, recording audio and logging.")
                img_path = save_frame_image(frame, prefix="unknown")
                audio_fname = os.path.splitext(os.path.basename(img_path))[0] + ".wav"
                audio_path = os.path.join(OUTPUT_DIR, audio_fname)
                record_audio(audio_path, seconds=AUDIO_SECONDS)
                append_record(status="Unauthorized", image_path=img_path, audio_path=audio_path)
                st.success("Logged unauthorized event.")
                time.sleep(1)
            elif detected_authorized_names:
                info_box.info(f"Authorized detected: {', '.join(set(detected_authorized_names))}")
              
            else:
                info_box.info("No faces detected.")

            time.sleep(0.05)

            if not st.session_state.running:
                break

    except Exception as e:
        st.error(f"Detection error: {e}")
    finally:
        if cap is not None:
            cap.release()
        placeholder.empty()
        info_box.empty()
        st.session_state.running = False

elif menu == "Results":
    st.header("Results / Logged Events")
    if os.path.exists(RECORDS_FILE):
        df = pd.read_excel(RECORDS_FILE, engine="openpyxl")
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
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                col.image(img, use_column_width=True)
            else:
                col.write("No image")
            audio_path = row.get("audio_path", "")
            if isinstance(audio_path, str) and audio_path and os.path.exists(audio_path):
                col.audio(open(audio_path, "rb").read(), format="audio/wav")
    else:
        st.info("No records found. Unauthorized events will be logged to records.xlsx when detection runs.")
