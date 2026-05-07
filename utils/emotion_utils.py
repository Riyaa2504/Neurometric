import numpy as np

emotion_labels = ['angry', 'disgust', 'fear',
                  'happy', 'sad', 'surprise', 'neutral']

def detect_emotion(model, roi):

    prediction = model.predict(roi, verbose=0)[0]

    max_index = np.argmax(prediction)

    emotion = emotion_labels[max_index]

    confidence = prediction[max_index]

    return emotion, confidence