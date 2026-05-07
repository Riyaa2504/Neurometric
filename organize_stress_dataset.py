import os
import shutil

FER_DIR = "FER"
splits = ["train", "test"]

stress_map = {
    "happy": "low",
    "neutral": "low",
    "sad": "medium",
    "surprise": "medium",
    "angry": "high",
    "fear": "high",
    "disgust": "high"
}

for split in splits:
    split_dir = os.path.join(FER_DIR, split)

    for emotion in os.listdir(split_dir):
        emotion_path = os.path.join(split_dir, emotion)
        if not os.path.isdir(emotion_path):
            continue

        stress_level = stress_map.get(emotion)
        if not stress_level:
            continue

        stress_path = os.path.join(split_dir, stress_level)
        os.makedirs(stress_path, exist_ok=True)

        for img in os.listdir(emotion_path):
            shutil.move(os.path.join(emotion_path, img),
                        os.path.join(stress_path, img))

        os.rmdir(emotion_path)

print("✅ Dataset successfully reorganized")
