from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model

app = Flask(__name__)


# GLOBAL VARIABLES

camera = None
model = None
detection_running = False

latest_label = "Stopped"
latest_confidence = 0

# Prediction smoothing
prediction_history = []

# Labels
labels = ['Calm', 'Neutral', 'Tense']

# =========================
# FACE DETECTOR
# =========================
face_cascade = cv2.CascadeClassifier(
    'model/haarcascade_frontalface_default.xml'
)

# =========================
# START DETECTION
# =========================
@app.route('/start_detection')
def start_detection():

    global camera
    global model
    global detection_running

    if not detection_running:

        print("Loading Stress Detection Model...")

        model = load_model(
            "model/stress_model.h5",
            compile=False
        )

        print("Opening Webcam...")

        camera = cv2.VideoCapture(0, cv2.CAP_MSMF)

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        time.sleep(2)

        detection_running = True

    return "Detection Started"


# =========================
# STOP DETECTION
# =========================
@app.route('/stop_detection')
def stop_detection():

    global camera
    global detection_running
    global latest_label
    global latest_confidence
    global prediction_history

    detection_running = False

    latest_label = "Stopped"
    latest_confidence = 0

    prediction_history.clear()

    if camera is not None:
        camera.release()
        camera = None

    cv2.destroyAllWindows()

    return "Detection Stopped"


# =========================
# VIDEO STREAM
# =========================
def gen_frames():

    global latest_label
    global latest_confidence
    global prediction_history

    while True:

        # If detection OFF
        if not detection_running or camera is None:

            blank = np.zeros((480, 640, 3), dtype=np.uint8)

            cv2.putText(
                blank,
                "Detection Stopped",
                (170, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )

            ret, buffer = cv2.imencode('.jpg', blank)

            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' +
                   frame +
                   b'\r\n')

            continue

        # Read webcam frame
        success, frame = camera.read()

        if not success:
            continue

        # Mirror effect
        frame = cv2.flip(frame, 1)

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect face
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=7,
            minSize=(60, 60)
        )

        # No face detected
        if len(faces) == 0:

            latest_label = "No Face"
            latest_confidence = 0

        # Process faces
        for (x, y, w, h) in faces:

            roi_gray = gray[y:y+h, x:x+w]

            try:
                roi_gray = cv2.resize(roi_gray, (48, 48))
            except:
                continue

            # Normalize
            roi = roi_gray.astype("float32") / 255.0

            # Reshape
            roi = np.reshape(roi, (1, 48, 48, 1))

            # =========================
            # MODEL PREDICTION
            # =========================
            prediction = model.predict(roi, verbose=0)

            confidence = np.max(prediction)

            max_index = np.argmax(prediction)

            # =========================
            # TEMPORAL SMOOTHING
            # =========================
            prediction_history.append(max_index)

            if len(prediction_history) > 10:
                prediction_history.pop(0)

            max_index = max(
                set(prediction_history),
                key=prediction_history.count
            )

            # =========================
            # SCORES
            # =========================
            calm_score = prediction[0][0]
            neutral_score = prediction[0][1]
            tense_score = prediction[0][2]

            # =========================
            # ADVANCED STRESS LOGIC
            # =========================

            stress_label = "Neutral"

            # Low confidence
            if confidence < 0.55:

                stress_label = "Analyzing..."

            # Smiling / laughing logic
            elif neutral_score > 0.75 and tense_score < 0.15:

                stress_label = "Calm"

            # Calm prediction
            elif calm_score > 0.60:

                stress_label = "Relaxed"

            # High stress
            elif tense_score > 0.60:

                stress_label = "High Stress"

            # Moderate stress
            elif tense_score > 0.35:

                stress_label = "Moderate Stress"

            # Default
            else:

                stress_label = "Neutral"

            # Update dashboard values
            latest_label = stress_label
            latest_confidence = round(float(confidence * 100), 2)

            # Final label
            label_text = f"{stress_label} ({latest_confidence}%)"

            # =========================
            # COLOR LOGIC
            # =========================
            if "Low" in stress_label or "Relaxed" in stress_label:

                color = (0, 255, 0)

            elif "Neutral" in stress_label:

                color = (0, 255, 255)

            elif "High" in stress_label or "Moderate" in stress_label:

                color = (0, 0, 255)

            else:

                color = (255, 255, 255)

            # Face rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            # Prediction label
            cv2.putText(
                frame,
                label_text,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)

        if not ret:
            continue

        frame = buffer.tobytes()

        # Stream frame
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame +
               b'\r\n')


# =========================
# HOME PAGE
# =========================
@app.route('/')
def home():

    return render_template('index.html')


# =========================
# VIDEO ROUTE
# =========================
@app.route('/video')
def video():

    return Response(
        gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# =========================
# DASHBOARD
# =========================
@app.route('/dashboard')
def dashboard():

    return render_template('dashboard.html')


# =========================
# LIVE STATS API
# =========================
@app.route('/stats')
def stats():

    return jsonify({
        "label": latest_label,
        "confidence": latest_confidence,
        "running": detection_running
    })

# =========================
# TEST IMAGE ROUTE
# =========================
@app.route('/test_image')
def test_image():

    global model

    if model is None:

        model = load_model(
            "model/stress_model.h5",
            compile=False
        )

    image_path = "static/uploads/test.jpg"

    img = cv2.imread(image_path)

    if img is None:
        return "Image not found"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=7
    )

    for (x, y, w, h) in faces:

        roi_gray = gray[y:y+h, x:x+w]

        roi_gray = cv2.resize(roi_gray, (48, 48))

        roi = roi_gray.astype("float32") / 255.0

        roi = np.reshape(roi, (1, 48, 48, 1))

        prediction = model.predict(roi, verbose=0)

        confidence = np.max(prediction)

        calm_score = prediction[0][0]
        neutral_score = prediction[0][1]
        tense_score = prediction[0][2]

        # Improved logic
        if neutral_score > 0.75 and tense_score < 0.15:

            stress_label = "Low Stress"

        elif calm_score > 0.60:

            stress_label = "Relaxed"

        elif tense_score > 0.60:

            stress_label = "High Stress"

        elif tense_score > 0.35:

            stress_label = "Moderate Stress"

        else:

            stress_label = "Neutral"

        confidence_percent = round(
            float(confidence * 100),
            2
        )

        cv2.rectangle(
            img,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            img,
            f"{stress_label} ({confidence_percent}%)",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    output_path = "static/uploads/output.jpg"

    cv2.imwrite(output_path, img)

    return render_template(
        "image_result.html",
        image_path=output_path
    )


# =========================
# MAIN
# =========================
if __name__ == '__main__':

    app.run(debug=True)