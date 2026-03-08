import os
import random
import shutil
import subprocess
from pathlib import Path

import cv2
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO


# =========================
# 1. Download dataset (Kaggle)
# =========================

def download_dataset():
    path = kagglehub.dataset_download("tamimresearch/weather-detection-image-dataset")
    print("Path to dataset files:", path)
    print("Top-level contents:", os.listdir(path))
    return path


# =========================
# 2. Explore dataset structure
# =========================

def explore_dataset(dataset_path: str):
    from PIL import Image  # only for debugging / optional

    classes = sorted(
        [
            d
            for d in os.listdir(dataset_path)
            if os.path.isdir(os.path.join(dataset_path, d))
        ]
    )
    print("Detected classes:", classes)
    num_images = sum(
        len(os.listdir(os.path.join(dataset_path, cls))) for cls in classes
    )
    print(f"Total images: {num_images}")

    # Show one sample image
    sample_img_path = os.path.join(
        dataset_path, classes[0], os.listdir(os.path.join(dataset_path, classes[0]))[0]
    )
    img = cv2.imread(sample_img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb)
    plt.title("Sample weather image")
    plt.axis("off")
    plt.show()

    return classes


# =========================
# 3. Prepare YOLO dataset structure (dummy labels)
# =========================

def prepare_yolo_dataset(dataset_path: str, classes):
    yolo_path = "yolo_weather"
    yolo_path_full = Path(yolo_path)
    for split in ["train", "val", "test"]:
        (yolo_path_full / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_path_full / "labels" / split).mkdir(parents=True, exist_ok=True)

    all_images = []
    for cls in classes:
        cls_path = os.path.join(dataset_path, cls)
        imgs = [
            os.path.join(cls_path, f)
            for f in os.listdir(cls_path)
            if f.lower().endswith((".jpg", ".png", ".jpeg"))
        ]
        all_images.extend(imgs)

    random.shuffle(all_images)
    train_end = int(0.8 * len(all_images))
    val_end = int(0.9 * len(all_images))

    splits = {
        "train": all_images[:train_end],
        "val": all_images[train_end:val_end],
        "test": all_images[val_end:],
    }

    for split_name, imgs in splits.items():
        for img_path in imgs:
            dst_img_path = yolo_path_full / "images" / split_name / os.path.basename(
                img_path
            )
            shutil.copy(img_path, dst_img_path)

            # Dummy bounding box label (class 0, center box)
            label_path = (
                yolo_path_full
                / "labels"
                / split_name
                / f"{dst_img_path.stem}.txt"
            )
            with open(label_path, "w") as f:
                f.write("0 0.5 0.5 0.8 0.8\n")

    num_classes = 1  # single 'weather' class for demo
    print(f"YOLO dataset prepared at {yolo_path_full} with {num_classes} classes.")
    return str(yolo_path_full), splits, num_classes


# =========================
# 4. Create dataset.yaml
# =========================

def create_dataset_yaml(yolo_path: str, num_classes: int):
    yaml_content = f"""
path: {yolo_path}
train: images/train
val: images/val
test: images/test

nc: {num_classes}
names: ['weather']
"""
    yaml_path = Path("dataset.yaml")
    yaml_path.write_text(yaml_content)
    print(f"dataset.yaml created at {yaml_path.resolve()}")
    return str(yaml_path)


# =========================
# 5. Train YOLOv8 Nano (baseline)
# =========================

def train_yolov8(yaml_path: str):
    model = YOLO("yolov8n.pt")  # nano
    results = model.train(
        data=yaml_path,
        epochs=10,
        imgsz=640,
        batch=16,
        device="cpu",  # change to 'cuda' if you have GPU
    )
    print("Training completed.")
    return model


# =========================
# 6. Validate and gather metrics
# =========================

def evaluate_yolov8(model: YOLO, yaml_path: str):
    metrics = model.val(data=yaml_path)
    mAP50_95 = metrics.box.map50_95
    mAP50 = metrics.box.map50
    mAR = metrics.box.map

    print(f"mAP@0.5:0.95: {mAP50_95:.4f}")
    print(f"mAP@0.5: {mAP50:.4f}")
    print(f"mAR: {mAR:.4f}")

    speed_results = model.benchmark(save=False)
    fps = speed_results[0].get(
        "Speed_GPUs_1_inference_NVIDIA_T4_TensorRT", "N/A"
    )
    print(f"Speed (FPS approx): {fps}")
    return mAP50_95, mAP50, mAR, fps


# =========================
# 7. CLAHE preprocessing demo
# =========================

def apply_clahe_rgb(image_rgb):
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def clahe_demo(model: YOLO, splits):
    # take first test image
    test_img_path = list(splits["test"])[0]
    img_bgr = cv2.imread(test_img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    enhanced = apply_clahe_rgb(img_rgb)

    results_normal = model(img_rgb)[0]
    results_enhanced = model(enhanced)[0]
    print("Ran YOLO on original and CLAHE-enhanced images.")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(img_rgb)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(enhanced)
    plt.title("CLAHE Enhanced")
    plt.axis("off")
    plt.show()


# =========================
# 8. (Optional) YOLOv5 CSPDarknet training via subprocess
# =========================

def train_yolov5_csp(yaml_path: str):
    if not Path("yolov5").exists():
        subprocess.run(
            ["git", "clone", "https://github.com/ultralytics/yolov5"],
            check=True,
        )
    os.chdir("yolov5")
    subprocess.run(["pip", "install", "-r", "requirements.txt"], check=True)
    subprocess.run(
        [
            "python",
            "train.py",
            "--data",
            yaml_path,
            "--weights",
            "yolov5s.pt",
            "--epochs",
            "10",
            "--img",
            "640",
            "--batch-size",
            "16",
        ],
        check=True,
    )
    # Validation
    subprocess.run(
        [
            "python",
            "val.py",
            "--data",
            yaml_path,
            "--weights",
            "runs/train/exp/weights/best.pt",
            "--task",
            "test",
        ],
        check=True,
    )
    os.chdir("..")


# =========================
# MAIN ENTRY
# =========================

if __name__ == "__main__":
    # 1–2: dataset
    dataset_path = download_dataset()
    classes = explore_dataset(dataset_path)

    # 3–4: YOLO structure + yaml
    yolo_path, splits, num_classes = prepare_yolo_dataset(dataset_path, classes)
    yaml_path = create_dataset_yaml(yolo_path, num_classes)

    # 5–6: YOLOv8 training + eval
    model = train_yolov8(yaml_path)
    evaluate_yolov8(model, yaml_path)

    # 7: CLAHE demo
    clahe_demo(model, splits)

    # 8: (optional) YOLOv5 (CSPDarknet) training
    # train_yolov5_csp(yaml_path)  # uncomment if you want to run this


