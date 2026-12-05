import os
import cv2
import numpy as np

def parse_cfg(cfg_path):
    blocks = []
    block = {}
    with open(cfg_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("["):
                if block:
                    blocks.append(block)
                block = {"type": line[1:-1].strip()}
            else:
                k, v = line.split("=", 1)
                block[k.strip()] = v.strip()
        if block:
            blocks.append(block)
    return blocks

def conv2d_nhwc(x, w, b, stride=1, pad=1, leaky=True):
    # x: (H, W, Cin), w: (Cout, Kh, Kw, Cin), b: (Cout,)
    H, W, Cin = x.shape
    Cout, Kh, Kw, _ = w.shape
    if pad > 0:
        x_pad = np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="constant")
    else:
        x_pad = x

    H_out = (H + 2 * pad - Kh) // stride + 1
    W_out = (W + 2 * pad - Kw) // stride + 1

    # Vectorized im2col sliding window via stride_tricks
    shape = (H_out, W_out, Kh, Kw, Cin)
    strides = (
        x_pad.strides[0] * stride,
        x_pad.strides[1] * stride,
        x_pad.strides[0],
        x_pad.strides[1],
        x_pad.strides[2],
    )
    patches = np.lib.stride_tricks.as_strided(x_pad, shape=shape, strides=strides)
    out = np.tensordot(patches, w, axes=([2, 3, 4], [1, 2, 3])) + b
    if leaky:
        out = np.where(out > 0, out, out * 0.1)
    return out.astype(np.float32)

def maxpool2d(x, size=2, stride=2):
    H, W, C = x.shape
    H_out, W_out = H // stride, W // stride
    return x[:H_out*stride, :W_out*stride, :].reshape(H_out, stride, W_out, stride, C).max(axis=(1, 3))

def upsample2d(x, stride=2):
    return np.repeat(np.repeat(x, stride, axis=0), stride, axis=1)

def run_explicit_yolov4_tiny(cfg_path, weights_path, img_path, names_path):
    blocks = parse_cfg(cfg_path)
    net_info = blocks[0]
    layers = blocks[1:]

    with open(names_path, "r") as f:
        classes = [c.strip() for c in f.readlines() if c.strip()]

    # Read Darknet binary header (5 int32 values in v0.2+) + FP32 weights
    with open(weights_path, "rb") as f:
        header = np.fromfile(f, dtype=np.int32, count=5)
        weights_data = np.fromfile(f, dtype=np.float32)

    # Preprocess image identically to cv2.dnn.blobFromImage(1/255.0, (416,416), swapRB=True)
    orig = cv2.imread(img_path)
    orig_h, orig_w = orig.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(orig, (416, 416)), cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0

    ptr = 0
    outputs = []
    yolo_heads = []
    layer0_in = x.copy()
    layer0_w_folded = None
    layer0_b_folded = None
    layer0_out = None

    for idx, layer in enumerate(layers):
        ltype = layer["type"]
        if ltype == "convolutional":
            filters = int(layer["filters"])
            size = int(layer["size"])
            stride = int(layer["stride"])
            pad = int(layer.get("pad", 0))
            pad_val = size // 2 if pad else 0
            bn = int(layer.get("batch_normalize", 0))
            act = layer.get("activation", "linear")
            Cin = x.shape[2]

            biases = weights_data[ptr : ptr + filters]; ptr += filters
            if bn:
                scales = weights_data[ptr : ptr + filters]; ptr += filters
                means = weights_data[ptr : ptr + filters]; ptr += filters
                vars_ = weights_data[ptr : ptr + filters]; ptr += filters

            num_w = filters * Cin * size * size
            w = weights_data[ptr : ptr + num_w].reshape(filters, Cin, size, size); ptr += num_w
            w = np.transpose(w, (0, 2, 3, 1))  # (Cout, Kh, Kw, Cin)

            # Fold Batch Normalization into Conv weights and bias
            if bn:
                inv_std = scales / np.sqrt(vars_ + 1e-5)
                w = w * inv_std[:, None, None, None]
                biases = biases - means * inv_std

            x = conv2d_nhwc(x, w, biases, stride=stride, pad=pad_val, leaky=(act == "leaky"))
            if idx == 0:
                layer0_w_folded = w.copy()
                layer0_b_folded = biases.copy()
                layer0_out = x.copy()

        elif ltype == "maxpool":
            size = int(layer["size"])
            stride = int(layer["stride"])
            x = maxpool2d(x, size=size, stride=stride)

        elif ltype == "route":
            route_ids = [int(r.strip()) for r in layer["layers"].split(",")]
            groups = int(layer.get("groups", 1))
            group_id = int(layer.get("group_id", 0))
            tensors = []
            for r in route_ids:
                target = idx + r if r < 0 else r
                t = outputs[target]
                if groups > 1:
                    c_chunk = t.shape[2] // groups
                    t = t[:, :, group_id * c_chunk : (group_id + 1) * c_chunk]
                tensors.append(t)
            x = np.concatenate(tensors, axis=2) if len(tensors) > 1 else tensors[0]

        elif ltype == "upsample":
            x = upsample2d(x, stride=int(layer["stride"]))

        elif ltype == "yolo":
            # Decode YOLO grid predictions
            mask = [int(m) for m in layer["mask"].split(",")]
            anchors = [int(a) for a in layer["anchors"].split(",")]
            anchors = [(anchors[2 * m], anchors[2 * m + 1]) for m in mask]
            gh, gw, _ = x.shape
            pred = x.reshape(gh, gw, len(anchors), 5 + len(classes))
            grid_y, grid_x = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
            bx = (1 / (1 + np.exp(-pred[..., 0])) + grid_x[..., None]) / gw
            by = (1 / (1 + np.exp(-pred[..., 1])) + grid_y[..., None]) / gh
            bw = (np.exp(pred[..., 2]) * np.array([a[0] for a in anchors])) / 416.0
            bh = (np.exp(pred[..., 3]) * np.array([a[1] for a in anchors])) / 416.0
            obj = 1 / (1 + np.exp(-pred[..., 4]))
            cls_prob = 1 / (1 + np.exp(-pred[..., 5:]))
            scores = obj[..., None] * cls_prob
            boxes = np.stack([bx - bw / 2, by - bh / 2, bw, bh], axis=-1)
            yolo_heads.append((boxes.reshape(-1, 4), scores.reshape(-1, len(classes))))

        outputs.append(x)

    print(f"Parsed {ptr}/{len(weights_data)} weights successfully.")

    # Apply Confidence + NMS post-processing
    all_boxes = np.concatenate([h[0] for h in yolo_heads], axis=0)
    all_scores = np.concatenate([h[1] for h in yolo_heads], axis=0)
    class_ids = np.argmax(all_scores, axis=1)
    confidences = all_scores[np.arange(len(all_scores)), class_ids]

    keep = confidences > 0.5
    f_boxes = all_boxes[keep]
    f_confs = confidences[keep]
    f_cids = class_ids[keep]

    pixel_boxes = []
    for b in f_boxes:
        pixel_boxes.append([int(b[0] * orig_w), int(b[1] * orig_h), int(b[2] * orig_w), int(b[3] * orig_h)])

    indices = cv2.dnn.NMSBoxes(pixel_boxes, f_confs.tolist(), 0.5, 0.4)
    print("\n=== EXPLICIT LAYER-BY-LAYER DETECTION RESULTS ===")
    for i in indices.flatten():
        print(f"Object: {classes[f_cids[i]]}, Confidence: {f_confs[i]*100:.2f}%")

    # Export Layer 0 (416x416x3 -> 208x208x32) in Q4.12 (int16, scale = 2^12 = 4096) for Vitis HLS C-Sim
    os.makedirs("hls_test_vectors", exist_ok=True)
    #SCALE = 4096.0  # Q4.12 fixed-point (4 integer bits, 12 fractional bits)
    SCALE = 1024.0  # Q6.10 fixed-point (6 integer bits, 10 fractional bits: range [-32, +32))
    in_q12 = np.clip(np.round(layer0_in * SCALE), -32768, 32767).astype(np.int16)
    w_q12 = np.clip(np.round(layer0_w_folded * SCALE), -32768, 32767).astype(np.int16)
    b_q12 = np.clip(np.round(layer0_b_folded * SCALE), -32768, 32767).astype(np.int16)
    out_q12 = np.clip(np.round(layer0_out * SCALE), -32768, 32767).astype(np.int16)

    in_q12.tofile("hls_test_vectors/layer0_input_int16.bin")
    w_q12.tofile("hls_test_vectors/layer0_weights_int16.bin")
    b_q12.tofile("hls_test_vectors/layer0_bias_int16.bin")
    out_q12.tofile("hls_test_vectors/layer0_golden_out_int16.bin")
    print("\nSaved Q4.12 int16 golden test vectors to E:\\Vivado_Projects\\yolov4_tiny\\hls_test_vectors\\")

if __name__ == "__main__":
    run_explicit_yolov4_tiny("yolov4-tiny.cfg", "yolov4-tiny.weights", "test.jpg", "coco.names")