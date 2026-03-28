import cv2

# Load pre-trained Haar Casecade Classifier for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Initalize video capture (use webcam)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: could not open webcam")
    exit()

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    if not ret:
        print("Errror: Failed to capture image")
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale image
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    #Draw a Rectangels around the faces
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, w + h), (15, 255, 255), 2)

    # Display the count of faces
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, f'People Count: {len(faces)}', (10, 30), font, 1, (0, 0, 0), 2, cv2.LINE_AA)

    # Display the frame with face detection people count
    cv2.imshow('Face Tracking and Counting', frame)

    #Exit the loop  when the 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close the window
cap.release()
cv2.destroyAllWindows()