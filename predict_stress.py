from flask import Flask, render_template, Response
import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model

app = Flask(__name__)

# =========================
# LOAD STRESS MODEL
# =========================
model = load_model("model/stress_model.h5", compile=False)

labels = ['Calm', 'Neutral', 'Tense']

# =========================
# FACE DETECTOR
# =========================
face_cascade = cv2.CascadeClassifier(
    'model/haarcascade_frontalface_default.xml'
)

# =========================
# WEBCAM
# =========================
camera = cv2.VideoCapture(0, cv2.CAP_MSMF)

time.sleep(2)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# =========================
# VIDEO STREAM
# =========================
def gen_frames():

    while True:

        success, frame = camera.read()

        if not success:
            continue

        # Mirror effect
        frame = cv2.flip(frame, 1)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        for (x, y, w, h) in faces:

            roi_gray = gray[y:y+h, x:x+w]

            try:
                roi_gray = cv2.resize(roi_gray, (48, 48))
            except:
                continue

            roi = roi_gray.astype('float') / 255.0

            roi = np.reshape(roi, (1, 48, 48, 1))

            # Prediction
            prediction = model.predict(roi, verbose=0)

            max_index = np.argmax(prediction)

            stress_label = labels[max_index]

            confidence = prediction[0][max_index]

            label = f"{stress_label} ({confidence:.2f})"

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            # Text
            cv2.putText(
                frame,
                label,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)

        if not ret:
            continue

        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame +
               b'\r\n')


# =========================
# ROUTES
# =========================
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(
        gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')


# =========================
# MAIN
# =========================
if __name__ == '__main__':
    app.run(debug=True)