import cv2
import mediapipe as mp
import numpy as np
import copy

# MediaPipe setup
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Webcam (HD)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


# Window
WINDOW_NAME = "Neon Highlight (Dim Background)"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 1280, 720)

# Parameters
CLONE_OFFSET_X = 150
DIM_ALPHA = 0.3

# Video Writer (FIXED)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    "clone_pose.mp4",
    fourcc,
    20.0,
    (w, h)   
)

print("Recording video to clone_pose.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror camera feed
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Pose detection
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    real_pose_layer = np.zeros_like(frame)
    clone_pose_layer = np.zeros_like(frame)

    if results.pose_landmarks:
        # REAL pose (unchanged colors)
        mp_draw.draw_landmarks(
            real_pose_layer,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_draw.DrawingSpec(color=(0, 255, 255), thickness=3, circle_radius=4),
            mp_draw.DrawingSpec(color=(255, 0, 255), thickness=3)
        )

        # CLONE pose (TRUE MIRROR)
        clone_landmarks = copy.deepcopy(results.pose_landmarks)
        for lm in clone_landmarks.landmark:
            lm.x = 1.0 - lm.x              # mirror horizontally
            lm.x += CLONE_OFFSET_X / w     # shift clone
            lm.x = min(max(lm.x, 0.0), 1.0)

        mp_draw.draw_landmarks(
            clone_pose_layer,
            clone_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_draw.DrawingSpec(color=(0, 180, 255), thickness=3, circle_radius=4),
            mp_draw.DrawingSpec(color=(180, 0, 255), thickness=3)
        )

    # Neon mask
    combined_pose_layer = cv2.add(real_pose_layer, clone_pose_layer)
    neon_mask = cv2.cvtColor(combined_pose_layer, cv2.COLOR_BGR2GRAY)
    _, neon_mask = cv2.threshold(neon_mask, 10, 255, cv2.THRESH_BINARY)

    # Dim background
    black_bg = np.zeros_like(frame)
    dim_frame = cv2.addWeighted(frame, DIM_ALPHA, black_bg, 1 - DIM_ALPHA, 0)

    dim_no_neon = cv2.bitwise_and(
        dim_frame,
        dim_frame,
        mask=cv2.bitwise_not(neon_mask)
    )

    # Neon glow
    real_glow = cv2.GaussianBlur(real_pose_layer, (35, 35), 0)
    real_neon = cv2.addWeighted(real_glow, 1.5, real_pose_layer, 1.0, 0)

    clone_glow = cv2.GaussianBlur(clone_pose_layer, (35, 35), 0)
    clone_neon = cv2.addWeighted(clone_glow, 1.5, clone_pose_layer, 1.0, 0)

    neon_full = cv2.add(real_neon, clone_neon)

    # Final composite
    final_output = cv2.add(
        dim_no_neon.astype(np.uint8),
        neon_full.astype(np.uint8)
    )

    # Labels
    cv2.putText(final_output, "YOU", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.putText(final_output, "CLONE", (w - 220, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

    # RECORD + DISPLAY (FIX)
    out.write(final_output)   # ✅ THIS WAS MISSING
    cv2.imshow(WINDOW_NAME, final_output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
out.release()
cv2.destroyAllWindows()
