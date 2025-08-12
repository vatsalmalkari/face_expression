from PIL import Image
from torchvision import transforms
from model import EmotionCNN

def get_live_emotion_recognition_script():
    script_content = """
import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from model import EmotionCNN

# Load model

model_path = 'models/improved_model.pt'
num_classes = 7
model = EmotionCNN(num_classes=num_classes)
model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
model.eval()
print("Model loaded successfully.")


# emotion classes
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# single face image
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

def predict_emotion(face_img):
    # numpy array to a PIL Image
    face_pil = Image.fromarray(face_img)
    face_tensor = transform(face_pil).unsqueeze(0)
    # Prediction with the model
    with torch.no_grad():
        output = model(face_tensor)
        _, predicted_class = torch.max(output, 1)
        return emotion_labels[predicted_class.item()]

def main():
    # Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Capture video from the webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open video stream.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert the frame to grayscale for face detection
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the frame
        faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        for (x, y, w, h) in faces:
            # Crop the face region
            face = gray_frame[:y+h, x:x+w] 

            # Predict the emotion
            emotion = predict_emotion(face)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.2  
            font_thickness = 3  
            text_color = (255, 255, 255)  # White color
            text_size = cv2.getTextSize(emotion, font, font_scale, font_thickness)[0]
            text_x = x
            text_y = y - 20

            # Black background rectangle behind text
            cv2.rectangle(frame, (text_x - 5, text_y - text_size[-1] - 5),
                          (text_x + text_size[-2] + 5, text_y + 5), (0, 0, 0), cv2.FILLED)

            # Display emotion label
            cv2.putText(frame, emotion, (text_x, text_y), font, font_scale, text_color, font_thickness, cv2.LINE_AA)

            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Display output frame
        cv2.imshow("Emotion Recognition", frame)

        # 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release webcam and close all windows
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
"""
    return script_content

# Saves the script content
with open('app.py', 'w') as f:
    f.write(get_live_emotion_recognition_script())

print("Use the file 'app.py' to run the webcam detection")