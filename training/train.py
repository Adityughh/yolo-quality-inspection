"""
Fine-tune YOLOv8 on manufacturing defect dataset.

Usage:
    python training/train.py --data training/dataset.yaml --model yolov8n.pt --epochs 100
"""
import argparse
from ultralytics import YOLO


def train(args):
    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.img_size,
        batch=args.batch_size,
        lr0=args.lr,
        patience=20,
        save=True,
        save_period=10,
        val=True,
        plots=True,
        project="runs/train",
        name="defect_detection",
        exist_ok=True,
        augment=True,
        mosaic=1.0,
        mixup=0.1,
        degrees=10,
        fliplr=0.5,
        flipud=0.0,
    )

    # Copy best weights
    import shutil
    from pathlib import Path
    best = Path("runs/train/defect_detection/weights/best.pt")
    if best.exists():
        Path("models").mkdir(exist_ok=True)
        shutil.copy(best, "models/best.pt")
        print(f"Best model saved to models/best.pt")

    return results


def validate(args):
    model = YOLO("models/best.pt")
    metrics = model.val(data=args.data, imgsz=args.img_size)
    print(f"\n=== Validation Results ===")
    print(f"mAP@0.5:    {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="training/dataset.yaml")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if args.validate_only:
        validate(args)
    else:
        train(args)
