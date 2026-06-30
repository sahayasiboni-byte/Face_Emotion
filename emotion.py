import cv2
import av
import time
import csv
from datetime import datetime
import streamlit as st
from deepface import DeepFace
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

# Streamlit UI
st.title("😊 Real-Time Face Emotion Recognition")
st.markdown("### OpenCV + DeepFace + Streamlit")

# CSV file
csv_file = "emotion_report.csv"

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Emotion colors
emotion_colors = {
    "happy": (0, 255, 0),
    "sad": (255, 0, 0),
    "angry": (0, 0, 255),
    "surprise": (255, 255, 0),
    "fear": (255, 0, 255),
    "disgust": (0, 255, 255),
    "neutral": (255, 255, 255),
    "unknown": (128, 128, 128)
}


class EmotionProcessor(VideoProcessorBase):

    def __init__(self):
        self.prev_time = time.time()

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        face_count = len(faces)

        for (x, y, w, h) in faces:

            face_roi = img[y:y+h, x:x+w]

            try:
                result = DeepFace.analyze(
                    face_roi,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True
                )

                if isinstance(result, list):
                    result = result[0]

                emotion = result["dominant_emotion"]
                confidence = result["emotion"][emotion]

                # Save to CSV
                with open(csv_file, "a", newline="") as file:
                    writer = csv.writer(file)

                    writer.writerow([
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        emotion,
                        round(confidence, 2)
                    ])

            except Exception:
                emotion = "unknown"
                confidence = 0

            color = emotion_colors.get(emotion.lower(), (0, 255, 0))

            # Draw face rectangle
            cv2.rectangle(
                img,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            # Emotion label
            label = f"{emotion} ({confidence:.1f}%)"

            cv2.putText(
                img,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        # FPS
        current_time = time.time()
        fps = 1 / (current_time - self.prev_time)
        self.prev_time = current_time

        # Dark information panel
        cv2.rectangle(img, (0, 0), (300, 120), (0, 0, 0), -1)

        # Face count
        cv2.putText(
            img,
            f"Faces: {face_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # FPS
        cv2.putText(
            img,
            f"FPS: {int(fps)}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # Timestamp
        current_datetime = datetime.now().strftime("%H:%M:%S")

        cv2.putText(
            img,
            current_datetime,
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )


webrtc_streamer(
    key="emotion",
    video_processor_factory=EmotionProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    }
)

# Download button
try:
    with open(csv_file, "rb") as file:
        st.download_button(
            label="📥 Download Emotion Report",
            data=file,
            file_name="emotion_report.csv",
            mime="text/csv"
        )
except FileNotFoundError:
    st.info("No report generated yet.")  