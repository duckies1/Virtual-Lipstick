import cv2
import dlib
import numpy as np
import faceBlendCommon as fbc  # your face blending code module
import matplotlib.pyplot as plt

# Paths
PREDICTOR_PATH = r"models\shape_predictor_68_face_landmarks.dat"

# Setup dlib detectors
faceDetect = dlib.get_frontal_face_detector()
landmark = dlib.shape_predictor(PREDICTOR_PATH)

fpt1 = [(35, 210),
        (70, 145),
        (122, 97), 
        (163, 120),
        (208, 97),
        (254, 140),
        (292, 205),
        (70, 210), 
        (120, 172),
        (163, 175),
        (205, 172),
        (265, 202),
        (70, 285),
        (100, 340), 
        (163, 370),
        (230, 335),
        (262, 280),
        (120, 265),
        (163, 270),
        (205, 265),]

idx = [48, 49, 50, 51, 52, 53, 54, 60, 61, 62, 63, 64, 59, 58, 57, 56, 55, 67, 66, 65]


cap = cv2.VideoCapture(0)
ret, cropped = cap.read()

# Load lips image & mask
lips = cv2.imread(r"lips.png", -1)
b, g, r, a = cv2.split(lips)
lips_bgr = cv2.merge([b, g, r])
lips_bgr = cv2.resize(lips_bgr, (330, 450))
mask = cv2.merge([a, a, a])
mask = cv2.resize(mask, (330, 450))

original_shape = (lips_bgr.shape)
new_shape = (cropped.shape)

# Scaling factors
scale_x = cropped.shape[1] / lips_bgr.shape[1]
scale_y = cropped.shape[0] / lips_bgr.shape[0]

# Scale each point
fpt1 = [(int(x * scale_x), int(y * scale_y)) for (x, y) in fpt1]

lips_bgr = cv2.resize(lips_bgr, (cropped.shape[1], cropped.shape[0]))
mask = cv2.resize(mask, (cropped.shape[1], cropped.shape[0]))

# Precompute fpt1 (landmarks for lips image)
rect = (0, 0, lips_bgr.shape[1], lips_bgr.shape[0])

dt = fbc.calculateDelaunayTriangles(rect, fpt1)

cap = cv2.VideoCapture(0)

FACE_DOWNSAMPLE_RATIO = 1

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame for mirror view
    # frame = cv2.flip(frame, 1)

    # Detect face(s)
    facerects = faceDetect(frame)
    if len(facerects) > 0:
        facerect = facerects[0]

        # Get face landmarks
        points2 = landmark(frame, facerect)
        fpt2 = []
        for p in idx:
            pt = (points2.part(p).x, points2.part(p).y)
            fpt2.append(pt)

        # Convert frame to float
        targetImage = np.float32(frame) / 255
        lipsWarped = np.zeros(targetImage.shape)
        lipsAlphaWarped = np.zeros(targetImage.shape)

        # Warp lips into face
        for i in range(len(dt)):
            t1 = [fpt1[dt[i][j]] for j in range(3)]
            t2 = [fpt2[dt[i][j]] for j in range(3)]
            fbc.warpTriangle(lips_bgr, lipsWarped, t1, t2)
            fbc.warpTriangle(mask, lipsAlphaWarped, t1, t2)

        lipsWarpedMask = lipsAlphaWarped / 255

        # Convert to float32 for accurate blending
        targetImage = frame.astype(np.float32) / 255.0
        lipsWarped = lipsWarped.astype(np.float32) / 255.0
        lipsAlphaWarped = lipsAlphaWarped.astype(np.float32) / 255.0

        # Convert mask to single channel (mean of 3 channels)
        alpha = cv2.cvtColor(lipsAlphaWarped, cv2.COLOR_BGR2GRAY)
        alpha = cv2.merge([alpha, alpha, alpha])  # replicate across channels

        # Gamma correction to preserve color richness
        lipsWarped = np.power(lipsWarped, 1.0 / 2.2)
        targetImage = np.power(targetImage, 1.0 / 2.2)

        # Blend
        out = alpha * lipsWarped + (1 - alpha) * targetImage

        # Convert back from gamma space
        out = np.power(out, 2.2)

        # Clip and convert back to uint8
        out = np.clip(out * 255, 0, 255).astype(np.uint8)


        cv2.imshow("Lips Filter", out)
    else:
        cv2.imshow("Lips Filter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
