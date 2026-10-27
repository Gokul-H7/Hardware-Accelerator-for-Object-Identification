
import cv2
import time
import numpy as np
import psutil

# ==========================================
# Configuration
# ==========================================
CFG_FILE = "yolov4-tiny.cfg"
WEIGHTS_FILE = "yolov4-tiny.weights"
NAMES_FILE = "coco.names"
IMAGE_FILE = "test.jpg"

INPUT_SIZE = (416, 416)
CONF_THRESHOLD = 0.50
NMS_THRESHOLD = 0.40
NUM_RUNS = 10
WARMUP_RUNS = 2

# ==========================================
# Load YOLOv4-Tiny
# ==========================================
net = cv2.dnn.readNetFromDarknet(
    CFG_FILE, WEIGHTS_FILE
)

net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

with open(NAMES_FILE, "r") as f:
    classes = [line.strip() for line in f]

image = cv2.imread(IMAGE_FILE)
if image is None:
    raise FileNotFoundError(IMAGE_FILE)

height, width = image.shape[:2]
output_layers = net.getUnconnectedOutLayersNames()

print("YOLOv4-Tiny loaded successfully!")

# ==========================================
# Preprocessing
# ==========================================
pre_start = time.perf_counter()

blob = cv2.dnn.blobFromImage(
    image,
    scalefactor=1 / 255.0,
    size=INPUT_SIZE,
    swapRB=True,
    crop=False
)

pre_time = time.perf_counter() - pre_start
net.setInput(blob)

# ==========================================
# Warm-up
# ==========================================
print("\nWarming up...")

for _ in range(WARMUP_RUNS):
    net.forward(output_layers)

# ==========================================
# Forward-pass benchmark
# ==========================================
latencies = []
cpu_usages = []
memory_usages = []

process = psutil.Process()

print("\nRunning 10 inference tests...\n")

for i in range(NUM_RUNS):

    cpu_before = process.cpu_times()
    start = time.perf_counter()

    outputs = net.forward(output_layers)

    latency = time.perf_counter() - start
    cpu_after = process.cpu_times()

    cpu_elapsed = (
        cpu_after.user + cpu_after.system
        - cpu_before.user - cpu_before.system
    )

    cpu_usage = 100 * cpu_elapsed / latency
    memory_mb = process.memory_info().rss / (1024 ** 2)

    latencies.append(latency)
    cpu_usages.append(cpu_usage)
    memory_usages.append(memory_mb)

    print(
        f"Run {i + 1:2d}: "
        f"Latency={latency:.3f}s, "
        f"FPS={1 / latency:.2f}, "
        f"CPU={cpu_usage:.1f}%, "
        f"RAM={memory_mb:.1f}MB"
    )

# ==========================================
# Postprocessing
# ==========================================
post_start = time.perf_counter()

boxes = []
confidences = []
class_ids = []

for output in outputs:
    for detection in output:

        # YOLO class score and objectness
        objectness = float(detection[4])
        class_scores = detection[5:]

        class_id = int(np.argmax(class_scores))
        class_score = float(class_scores[class_id])

        # OpenCV Darknet YOLO outputs contain
        # class confidence scores after objectness.
        # Do not multiply by objectness again.
        confidence = class_score

        if confidence < CONF_THRESHOLD:
            continue

        center_x = int(detection[0] * width)
        center_y = int(detection[1] * height)
        box_w = int(detection[2] * width)
        box_h = int(detection[3] * height)

        x = center_x - box_w // 2
        y = center_y - box_h // 2

        boxes.append([x, y, box_w, box_h])
        confidences.append(confidence)
        class_ids.append(class_id)

# NMS independently for each class
selected_indices = []

for class_id in set(class_ids):
    indices = [
        i for i, cid in enumerate(class_ids)
        if cid == class_id
    ]

    class_boxes = [boxes[i] for i in indices]
    class_confidences = [
        confidences[i] for i in indices
    ]

    kept = cv2.dnn.NMSBoxes(
        class_boxes,
        class_confidences,
        CONF_THRESHOLD,
        NMS_THRESHOLD
    )

    for local_idx in np.array(kept).flatten():
        selected_indices.append(indices[int(local_idx)])

post_time = time.perf_counter() - post_start

# ==========================================
# Display detected objects
# ==========================================
result = image.copy()

print("\n========== DETECTION RESULTS ==========")

for idx in selected_indices:

    x, y, w, h = boxes[idx]
    confidence = confidences[idx]
    class_name = classes[class_ids[idx]]

    # Clip coordinates to image boundaries
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width - 1, x + w)
    y2 = min(height - 1, y + h)

    cv2.rectangle(
        result,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    label = f"{class_name}: {confidence * 100:.1f}%"

    cv2.putText(
        result,
        label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    print(
        f"Object: {class_name}, "
        f"Confidence: {confidence * 100:.2f}%"
    )

cv2.imwrite("result.jpg", result)

# ==========================================
# Final benchmark report
# ==========================================
avg_latency = float(np.mean(latencies))
avg_fps = 1 / avg_latency

print("\n========== BENCHMARK RESULTS ==========")
print(f"Runs:                 {NUM_RUNS}")
print(f"Average latency:      {avg_latency * 1000:.2f} ms")
print(f"Average FPS:          {avg_fps:.2f}")
print(f"Average CPU usage:    {np.mean(cpu_usages):.1f}%")
print(f"Average RAM usage:    {np.mean(memory_usages):.1f} MB")
print(f"Maximum sampled RAM:  {max(memory_usages):.1f} MB")
print(f"Preprocessing:        {pre_time * 1000:.2f} ms")
print(f"Postprocessing:       {post_time * 1000:.2f} ms")
print(f"Detected objects:     {len(selected_indices)}")
print(f"Confidence threshold: {CONF_THRESHOLD * 100:.0f}%")
print(f"NMS threshold:        {NMS_THRESHOLD}")
print(f"Output tensors:       {[o.shape for o in outputs]}")
print("Saved image:          result.jpg")
print("=======================================")
