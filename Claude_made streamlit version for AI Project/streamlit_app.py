#=====================Instructions=====================

# Streamlit Community Cloud version.
#
# Put these files in the SAME folder of your GitHub repo:
#   streamlit_app.py  (this file)
#   requirements.txt
#   packages.txt
#   Saved_Model_Prototype_RF.joblib (and SVM / KNN / NN if you use them)
#
# On the cloud, a browser-to-server video connection usually needs a TURN server.
# Add these to the app's Secrets (App settings -> Secrets):
#   TWILIO_ACCOUNT_SID = "..."
#   TWILIO_AUTH_TOKEN  = "..."
# (or, for any other TURN provider: TURN_URL, TURN_USERNAME, TURN_CREDENTIAL)
#
# Use: press START, allow the camera, stand with your whole arm visible and your body
# perpendicular to the screen, do bicep curls. Press STOP to see the full plot.


#==================Key Choices==================

# Choose arm ("right" or "left")
rightOrLeft = "left"

# Choose model for detecting pose (1=MediaPipe, 2=OpenPose, 3=MoveNet)
# Only 1 is realistic on Community Cloud (free CPU, ~2.7 GB RAM, 100 MB GitHub file limit).
poseModel = 1

# Choose machine learning model for class prediction (1=Random Forest, 2=SVM, 3=KNN, 4=Neural Network)
# Prediction models only work (even a little well) with poseModel=1
predictionModel = 1

# Choose Minimum angle to be counted as a rep
minimumAngle = 60

secondsBetweenModelPredictions = 3

#==================Other Choices==================

#options for text of body parts
textColor = 255
textOffset = 15

minimumTimeBetweenReps = 0.5
minimumProminenceOfReps = 15 #see https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.peak_prominences.html#scipy.signal.peak_prominences

#size of averaging for counting reps
movingAverageSize = 3

MinimumConfidenceOfPrediction = 0.5 #0.5-1

predictionWhenUnsure = "..."

# Cloud-friendly settings
CAMERA_WIDTH = 640           # smaller frames = faster on the shared cloud CPU
CAMERA_HEIGHT = 480
CAMERA_FPS = 15
MEDIAPIPE_MODEL_COMPLEXITY = 0   # 0 (fastest), 1, or 2 (most accurate)
MAX_LIVE_SECONDS = 100       # how long the live chart keeps updating
CHART_POINTS = 100           # number of samples shown on the live chart
REP_WINDOW = 200             # number of recent samples searched for new reps
MAX_HISTORY = 3000           # memory cap per session (oldest samples are dropped)
KEEP_AFTER_TRIM = 1500

# OpenPose / MoveNet settings (only used if poseModel is 2 or 3)
OPENPOSE_THRESH = 0.1
OPENPOSE_RESOLUTION = 100    # max is 368, the higher the slower
MOVENET_INPUT_SIZE = 256     # 256 for thunder (slower, better), 192 for lightning (faster, worse)
MOVENET_URL = "https://www.kaggle.com/models/google/movenet/TensorFlow2/singlepose-thunder/4"

#=================Import requirements=================

import os
import time
import threading
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import av
import altair as alt
import cv2 as cv
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from streamlit_webrtc import webrtc_streamer, WebRtcMode

st.set_page_config(page_title="AI-Powered Movement Tracking for Rehabilitation")

# Always resolve files relative to this script, not the working directory
BASE_DIR = Path(__file__).resolve().parent
IS_CLOUD = str(BASE_DIR).startswith("/mount/src")

MODEL_FILES = {
    1: "Saved_Model_Prototype_RF.joblib",
    2: "Saved_Model_Prototype_SVM.joblib",
    3: "Saved_Model_Prototype_KNN.joblib",
    4: "Saved_Model_Prototype_NN.joblib",
}

#==================Body part names==================
# Note that right and left are switched for all pose models because the image is flipped

BODY_PARTS_MEDIAPIPE = [
    "Nose",
    "Right Eye (inner)", "Right Eye", "Right Eye (outer)",
    "Left Eye (inner)", "Left Eye", "Left Eye (outer)",
    "Right Ear", "Left Ear",
    "Mouth (right)", "Mouth (left)",
    "Right Shoulder", "Left Shoulder",
    "Right Elbow", "Left Elbow",
    "Right Wrist", "Left Wrist",
    "Right Pinky", "Left Pinky",
    "Right Index", "Left Index",
    "Right Thumb", "Left Thumb",
    "Right Hip", "Left Hip",
    "Right Knee", "Left Knee",
    "Right Ankle", "Left Ankle",
    "Right Heel", "Left Heel",
    "Right Foot Index", "Left Foot Index",
]

BODY_PARTS_OPENPOSE = {
    "Nose": 0, "Neck": 1,
    "Left Shoulder": 2, "Left Elbow": 3, "Left Wrist": 4,
    "Right Shoulder": 5, "Right Elbow": 6, "Right Wrist": 7,
    "Left Hip": 8, "Left Knee": 9, "Left Ankle": 10,
    "Right Hip": 11, "Right Knee": 12, "Right Ankle": 13,
    "Left Eye": 14, "Right Eye": 15, "Left Ear": 16, "Right Ear": 17,
    "Background": 18,
}

POSE_PAIRS_OPENPOSE = [
    ["Neck", "Right Shoulder"], ["Neck", "Left Shoulder"],
    ["Right Shoulder", "Right Elbow"], ["Right Elbow", "Right Wrist"],
    ["Left Shoulder", "Left Elbow"], ["Left Elbow", "Left Wrist"],
    ["Neck", "Right Hip"], ["Right Hip", "Right Knee"], ["Right Knee", "Right Ankle"],
    ["Neck", "Left Hip"], ["Left Hip", "Left Knee"], ["Left Knee", "Left Ankle"],
    ["Neck", "Nose"], ["Nose", "Right Eye"], ["Right Eye", "Right Ear"],
    ["Nose", "Left Eye"], ["Left Eye", "Left Ear"],
]

# (the original list was missing a comma after "Right Ankle", which merged two names)
BODY_PARTS_MOVENET = [
    "Nose",
    "Right Eye", "Left Eye",
    "Right Ear", "Left Ear",
    "Right Shoulder", "Left Shoulder",
    "Right Elbow", "Left Elbow",
    "Right Wrist", "Left Wrist",
    "Right Hip", "Left Hip",
    "Right Knee", "Left Knee",
    "Right Ankle", "Left Ankle",
]

POSE_PAIRS_MOVENET = [
    ["Right Shoulder", "Right Elbow"], ["Right Elbow", "Right Wrist"],
    ["Left Shoulder", "Left Elbow"], ["Left Elbow", "Left Wrist"],
    ["Right Hip", "Right Knee"], ["Right Knee", "Right Ankle"],
    ["Left Hip", "Left Knee"], ["Left Knee", "Left Ankle"],
    ["Nose", "Right Eye"], ["Right Eye", "Right Ear"],
    ["Nose", "Left Eye"], ["Left Eye", "Left Ear"],
]

#==================Pose backends==================
# Each backend has detect(img) -> dict of {body part name: (x, y)} and draws onto img.

def draw_label(img, name, x, y):
    cv.putText(img, name, (int(x) + textOffset, int(y) + textOffset),
               cv.FONT_HERSHEY_SIMPLEX, 0.5, (textColor, textColor, textColor))


class MediaPipeBackend:
    """One instance per user session (MediaPipe keeps tracking state between frames)."""

    def __init__(self):
        import mediapipe as mp
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=MEDIAPIPE_MODEL_COMPLEXITY,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect(self, img):
        h, w = img.shape[:2]
        results = self.pose.process(cv.cvtColor(img, cv.COLOR_BGR2RGB))
        points = {}
        if results.pose_landmarks:
            self.mp_draw.draw_landmarks(img, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
            for idx, lm in enumerate(results.pose_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                name = BODY_PARTS_MEDIAPIPE[idx]
                points[name] = (cx, cy)
                draw_label(img, name, cx, cy)
                cv.circle(img, (cx, cy), 7, (255, 0, 0), cv.FILLED)
        return points


class OpenPoseBackend:
    """Shared between sessions; inference is serialized with a lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.net = cv.dnn.readNet(str(BASE_DIR / "pose_iter_440000.caffemodel"),
                                  str(BASE_DIR / "pose_deploy.prototxt"))
        self.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)  # OpenCL isn't available on the cloud

    def detect(self, img):
        h, w = img.shape[:2]
        blob = cv.dnn.blobFromImage(img, 1.0 / 255, (OPENPOSE_RESOLUTION, OPENPOSE_RESOLUTION),
                                    (0, 0, 0), swapRB=False, crop=False)
        with self.lock:
            self.net.setInput(blob)
            output = self.net.forward()

        H, W = output.shape[2], output.shape[3]
        points = {}
        for name, i in BODY_PARTS_OPENPOSE.items():
            if name == "Background":
                continue
            _, conf, _, point = cv.minMaxLoc(output[0, i, :, :])
            if conf > OPENPOSE_THRESH:
                x = w * point[0] / W
                y = h * point[1] / H
                points[name] = (x, y)
                cv.circle(img, (int(x), int(y)), 8, (0, 255, 255), thickness=-1)
                draw_label(img, name, x, y)

        for a, b in POSE_PAIRS_OPENPOSE:
            if a in points and b in points:
                pa = (int(points[a][0]), int(points[a][1]))
                pb = (int(points[b][0]), int(points[b][1]))
                cv.line(img, pa, pb, (0, 255, 0), 2)
                cv.circle(img, pa, 5, (0, 0, 255), -1)
                cv.circle(img, pb, 5, (0, 0, 255), -1)
        return points


class MoveNetBackend:
    """Shared between sessions; inference is serialized with a lock."""

    def __init__(self):
        os.environ["TF_USE_LEGACY_KERAS"] = "1"
        import tensorflow as tf
        import tensorflow_hub as hub
        self.tf = tf
        self.lock = threading.Lock()
        self.model = hub.load(MOVENET_URL)

    def detect(self, img):
        tf = self.tf
        h, w = img.shape[:2]
        rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)  # MoveNet expects RGB, OpenCV gives BGR
        inp = tf.image.resize_with_pad(tf.expand_dims(rgb, axis=0), MOVENET_INPUT_SIZE, MOVENET_INPUT_SIZE)
        inp = tf.cast(inp, dtype=tf.int32)
        with self.lock:
            outputs = self.model.signatures["serving_default"](input=inp)
        keypoints = outputs["output_0"].numpy()[0, 0, :, :]  # 17 x [y, x, score], relative to the padded square

        # Undo the padding added by resize_with_pad
        side = max(h, w)
        pad_x, pad_y = (side - w) / 2, (side - h) / 2

        points = {}
        for idx, (ky, kx, score) in enumerate(keypoints):
            if score > 0.5:
                x, y = kx * side - pad_x, ky * side - pad_y
                name = BODY_PARTS_MOVENET[idx]
                points[name] = (x, y)
                cv.circle(img, (int(x), int(y)), 5, (0, 255, 0), -1)
                draw_label(img, name, x, y)

        for a, b in POSE_PAIRS_MOVENET:
            if a in points and b in points:
                cv.line(img, (int(points[a][0]), int(points[a][1])),
                        (int(points[b][0]), int(points[b][1])), (0, 255, 0), 2)
        return points


def joint_angle(shoulder, elbow, wrist):
    """Angle at the elbow in degrees (180 = straight arm), or None if a joint is missing."""
    if shoulder is None or elbow is None or wrist is None:
        return None
    a = np.subtract(shoulder, elbow)
    b = np.subtract(wrist, elbow)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 0:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / denom, -1, 1))))

#==================Per-user tracking state==================

class PoseSession:
    """
    Everything the video thread produces. One instance per browser session, kept in
    st.session_state. The video callback writes to it, the Streamlit script reads from it,
    and a lock protects the data. No Streamlit calls are made from the video thread.
    """

    def __init__(self, shared_backend=None):
        self.lock = threading.Lock()
        self.shared_backend = shared_backend
        self.backend = None
        self.reset()

    def reset(self):
        with self.lock:
            self.t0 = time.time()
            self.angles = []        # flipped, so contractions are on top
            self.times = []         # seconds since t0
            self.peak_marks = []    # angle at rep peaks, -100 elsewhere (so it's off-chart)
            self.rep_times = []
            self.reps = 0
            self.offset = 0         # how many old samples were dropped from the front
            self.last_peak_abs = -10**9
            self.last_raw = 180.0   # raw elbow angle; held when the arm isn't detected
            self.fps = None
            self.last_frame_time = None
            self.error = None

    # ---- called from the video thread ----
    def process(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv.flip(img, 1)
        raw = None
        try:
            if self.backend is None:
                self.backend = self.shared_backend if self.shared_backend is not None else MediaPipeBackend()
            points = self.backend.detect(img)
            side = "Right" if rightOrLeft == "right" else "Left"
            raw = joint_angle(points.get(f"{side} Shoulder"), points.get(f"{side} Elbow"), points.get(f"{side} Wrist"))
        except Exception as e:  # show the problem in the app instead of silently freezing the video
            with self.lock:
                self.error = f"{type(e).__name__}: {e}"
        self.add_sample(raw, time.time())
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def add_sample(self, raw_angle, now):
        with self.lock:
            if self.last_frame_time is not None and now > self.last_frame_time:
                inst = 1.0 / (now - self.last_frame_time)
                self.fps = inst if self.fps is None else 0.9 * self.fps + 0.1 * inst
            self.last_frame_time = now

            if raw_angle is not None:
                self.last_raw = raw_angle   # otherwise the line continues horizontally

            self.angles.append(int(180 - self.last_raw))
            self.times.append(now - self.t0)
            self.peak_marks.append(-100)
            self._update_reps()
            self._trim()

    def _update_reps(self):
        n = len(self.angles)
        if n < 5:
            return
        start = max(0, n - REP_WINDOW)
        window = uniform_filter1d(np.asarray(self.angles[start:], dtype=float), size=movingAverageSize)
        min_dist = max(1.0, minimumTimeBetweenReps * (self.fps or CAMERA_FPS))
        peaks, _ = find_peaks(window, height=180 - minimumAngle, distance=min_dist,
                              prominence=minimumProminenceOfReps)
        for p in peaks:
            idx = start + int(p)
            abs_idx = self.offset + idx
            if abs_idx - self.last_peak_abs >= min_dist:   # only count each rep once
                self.last_peak_abs = abs_idx
                self.reps += 1
                self.rep_times.append(self.times[idx])
                self.rep_times = self.rep_times[-10:]
                self.peak_marks[idx] = self.angles[idx]

    def _trim(self):
        if len(self.angles) > MAX_HISTORY:
            drop = len(self.angles) - KEEP_AFTER_TRIM
            del self.angles[:drop]
            del self.times[:drop]
            del self.peak_marks[:drop]
            self.offset += drop

    # ---- called from the Streamlit script ----
    def snapshot(self, last=None):
        with self.lock:
            sl = slice(-last, None) if last else slice(None)
            rt = self.rep_times[-5:]
            sec_per_rep = (rt[-1] - rt[0]) / (len(rt) - 1) if len(rt) >= 2 else 0.0
            return {
                "times": list(self.times[sl]),
                "angles": list(self.angles[sl]),
                "peaks": list(self.peak_marks[sl]),
                "total": len(self.angles),
                "reps": self.reps,
                "sec_per_rep": sec_per_rep,
                "error": self.error,
            }

#==================Prediction model==================

@st.cache_resource(show_spinner="Loading classification model...")
def load_prediction_model(kind):
    if kind == 4:
        os.environ["TF_USE_LEGACY_KERAS"] = "1"
        import tensorflow  # noqa: F401  (needed to unpickle a Keras model)
    return joblib.load(BASE_DIR / MODEL_FILES[kind])


def get_prediction(angle_sample):
    """Returns (written confidence, written prediction)."""
    model = load_prediction_model(predictionModel)
    x = np.multiply(angle_sample, 1 / 180)

    if predictionModel == 4:
        probs = np.asarray(model.predict(x.reshape(1, -1)))[0]
        quality = int(np.argmax(probs))
        confidence = float(np.max(probs))
    else:
        quality = int(model.predict([x])[0])
        confidence = float(np.max(model.predict_proba([x])[0]))

    if confidence <= MinimumConfidenceOfPrediction:
        return predictionWhenUnsure, predictionWhenUnsure
    label = {1: "Good", 0: "Bad"}.get(quality, predictionWhenUnsure)
    return f"{int(confidence * 100)}%", label

#==================Cached loaders==================

@st.cache_resource(show_spinner="Loading pose model...")
def load_shared_backend(kind):
    if kind == 2:
        return OpenPoseBackend()
    if kind == 3:
        return MoveNetBackend()
    return None  # MediaPipe is created per session inside the video thread


@st.cache_resource(ttl=3600, show_spinner=False)
def fetch_twilio_ice_servers(sid, token):
    from twilio.rest import Client
    return Client(sid, token).tokens.create().ice_servers  # exceptions are not cached


def get_ice_servers():
    """STUN alone is not enough on Community Cloud: a TURN relay is needed for most networks."""
    stun = [{"urls": ["stun:stun.l.google.com:19302"]}]
    try:
        sid = st.secrets.get("TWILIO_ACCOUNT_SID")
        token = st.secrets.get("TWILIO_AUTH_TOKEN")
        if sid and token:
            return fetch_twilio_ice_servers(sid, token), True
        if st.secrets.get("TURN_URL"):
            turn = {"urls": [st.secrets["TURN_URL"]],
                    "username": st.secrets.get("TURN_USERNAME", ""),
                    "credential": st.secrets.get("TURN_CREDENTIAL", "")}
            return stun + [turn], True
    except Exception:
        pass
    return stun, False

#==================Chart==================

def build_chart(times, angles, peaks):
    source = pd.DataFrame({"Time": times, "Angle": angles, "Peaks": peaks})
    axis = alt.Axis(labels=False, ticks=False, title=None)
    x = alt.X("Time:Q", axis=axis, scale=alt.Scale(type="linear", domain=[times[0], times[-1]]))
    y_scale = alt.Scale(type="linear", domain=[0, 180])

    line = alt.Chart(source).mark_line().encode(x=x, y=alt.Y("Angle:Q", axis=axis, scale=y_scale))
    points = alt.Chart(source).mark_circle(clip=True, color="red", size=300).encode(
        x=x, y=alt.Y("Peaks:Q", axis=axis, scale=y_scale))
    return line + points


def stream_data(string):
    for word in string.split(" "):
        time.sleep(0.04)
        yield word + " "

#==================Streamlit==================

st.title("AI-Powered Movement Tracking for Rehabilitation")

# Surface import / file problems in the app instead of failing silently in a background thread
try:
    if poseModel == 1:
        import mediapipe  # noqa: F401
    shared_backend = load_shared_backend(poseModel)
except Exception as e:
    st.error(f"Could not load the pose model: {type(e).__name__}: {e}")
    st.stop()

predictor_error = None
try:
    load_prediction_model(predictionModel)
except Exception as e:
    predictor_error = f"{type(e).__name__}: {e}"
    st.sidebar.warning(f"Quality prediction is disabled. Could not load the model: {predictor_error}")

if "session" not in st.session_state:
    st.session_state.session = PoseSession(shared_backend)
session = st.session_state.session

ice_servers, has_turn = get_ice_servers()
if IS_CLOUD and not has_turn:
    st.warning("No TURN server is configured (see the instructions at the top of the file). "
               "The camera will probably not connect on Community Cloud.")

webrtc_ctx = webrtc_streamer(
    key="streamer",
    mode=WebRtcMode.SENDRECV,
    video_frame_callback=session.process,
    media_stream_constraints={
        "video": {
            "width": {"ideal": CAMERA_WIDTH},
            "height": {"ideal": CAMERA_HEIGHT},
            "frameRate": {"ideal": CAMERA_FPS},
        },
        "audio": False,
    },
    rtc_configuration={"iceServers": ice_servers},
    async_processing=True,
)

dataColumn, chartColumn = st.columns([1, 3])

with dataColumn:
    repsCell = st.empty()
    secPerRepCell = st.empty()

with st.sidebar:
    with st.chat_message("assistant"):
        predictionCell = st.empty()

with chartColumn:
    chartCell = st.empty()

errorCell = st.empty()

# Start fresh every time the camera is (re)started
playing = webrtc_ctx.state.playing
if playing and not st.session_state.get("was_playing", False):
    session.reset()
st.session_state.was_playing = playing

if playing:
    chartCell.info("Warming up... keep your whole arm in view.")

countdownForModelPrediction = secondsBetweenModelPredictions
lastTick = time.time()
loopStart = time.time()

while webrtc_ctx.state.playing and (time.time() - loopStart) < MAX_LIVE_SECONDS:

    time.sleep(0.1)  # keeps the loop from hogging the CPU

    snap = session.snapshot(last=CHART_POINTS)

    if snap["error"]:
        errorCell.error(f"Pose detection error: {snap['error']}")

    if snap["total"] <= CHART_POINTS:
        continue

    chartCell.altair_chart(build_chart(snap["times"], snap["angles"], snap["peaks"]))
    repsCell.write("Reps: " + str(snap["reps"]))
    secPerRepCell.write(f"Seconds per Rep: {snap['sec_per_rep']:.1f}")

    now = time.time()
    countdownForModelPrediction -= now - lastTick
    lastTick = now

    if countdownForModelPrediction <= 0:
        countdownForModelPrediction = secondsBetweenModelPredictions

        confidence, prediction = predictionWhenUnsure, predictionWhenUnsure
        if predictor_error is None and len(snap["angles"]) >= 50:
            try:
                confidence, prediction = get_prediction(snap["angles"][-50:])
            except Exception as e:
                predictor_error = f"{type(e).__name__}: {e}"

        message = ("I predict that you are doing a **" + str(prediction) + "** job. "
                   + (":smiley:" if prediction == "Good" else ":worried:")
                   + " I am **" + str(confidence) + "** confident.")
        with predictionCell.container():
            st.write_stream(stream_data(message))

if webrtc_ctx.state.playing:
    st.info(f"Live view paused after {MAX_LIVE_SECONDS} seconds. Press STOP, then START, to continue.")
else:
    # Camera stopped: show the whole recorded session
    snap = session.snapshot()
    if snap["total"] > CHART_POINTS:
        chartCell.altair_chart(build_chart(snap["times"], snap["angles"], snap["peaks"]))
        repsCell.write("Reps: " + str(snap["reps"]))
        secPerRepCell.write(f"Seconds per Rep: {snap['sec_per_rep']:.1f}")
    else:
        chartCell.info("Press START and allow camera access to begin.")
