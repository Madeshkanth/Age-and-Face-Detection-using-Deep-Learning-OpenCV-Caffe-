import cv2
import numpy as np

# Load pre-trained face detection model (Caffe)
face_proto = r"M:\ass\deploy.prototxt"
face_model = r"M:\ass\res10_300x300_ssd_iter_140000_fp16.caffemodel"

# Load pre-trained age detection model (Caffe)
age_proto = r"M:\ass\age_deploy.prototxt"
age_model = r"M:\ass\age_net.caffemodel"
 

# Age list
AGE_BUCKETS = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']

# Load networks
face_net = cv2.dnn.readNet(face_model, face_proto)
age_net = cv2.dnn.readNet(age_model, age_proto)

def detect_faces(net, frame, conf_threshold=0.7):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], False, False)
    net.setInput(blob)
    detections = net.forward()
    boxes = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            boxes.append(box.astype(int))
    return frame, boxes

def predict_age(face, age_net):
    blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), [78.4263377603, 87.7689143744, 114.895847746], swapRB=False)
    age_net.setInput(blob)
    preds = age_net.forward()
    age = AGE_BUCKETS[preds[0].argmax()]
    return age

def process_image(image_path):
    frame = cv2.imread(image_path)

    if frame is None:
        print(f"Error: Image not found at {image_path}")
        return

    frame, face_boxes = detect_faces(face_net, frame)

    for (x1, y1, x2, y2) in face_boxes:
        face = frame[max(0, y1-20):min(y2+20, frame.shape[0]-1),
                     max(0, x1-20):min(x2+20, frame.shape[1]-1)]
        age = predict_age(face, age_net)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Age: {age}", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow("Age Prediction", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Example usage
image_path = r"M:\ass\download.jpg"
process_image(image_path)
