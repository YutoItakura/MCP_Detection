"""
リアルタイム物体検出 OpenCV表示スクリプト
MCPサーバーから独立して実行される
"""

import argparse
import sys
import time
import json
import os

# OpenCVをultralyticsより先にインポートしてオリジナル関数を保持
import cv2
_original_imshow = cv2.imshow
_original_waitKey = cv2.waitKey
_original_destroyAllWindows = cv2.destroyAllWindows

from ultralytics import YOLO

# ultralyticsがcv2をパッチするので、オリジナル関数を復元
cv2.imshow = _original_imshow
cv2.waitKey = _original_waitKey
cv2.destroyAllWindows = _original_destroyAllWindows


def main():
    parser = argparse.ArgumentParser(description="Real-time Object Detection Display")
    parser.add_argument("--camera", type=int, default=0, help="Camera ID")
    parser.add_argument("--model", type=str, default="n", help="Model size (n/s/m/l/x)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IOU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--classes", type=int, nargs="+", default=None, help="Class IDs to detect")
    args = parser.parse_args()

    # モデルロード
    print(f"Loading model: yolov8{args.model}.pt")
    model = YOLO(f"C:\\Users\\y1120\\MCP\\yolov8{args.model}.onnx", verbose=False)

    # カメラ起動
    print(f"Starting camera: {args.camera}")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        sys.exit(1)

    # FPS計算用
    frame_count = 0
    start_time = time.time()
    fps = 0.0
    
    # 設定ファイル監視用
    config_file = os.path.join(os.path.dirname(__file__), "camera_config.json")
    last_config_time = 0
    current_model_size = args.model
    current_conf = args.conf
    current_iou = args.iou
    current_imgsz = args.imgsz
    current_classes = args.classes

    print("Press 'q' or ESC to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read frame")
            break

        # 設定ファイルチェック（10フレームごと）
        if frame_count % 10 == 0 and os.path.exists(config_file):
            try:
                mtime = os.path.getmtime(config_file)
                if mtime > last_config_time:
                    with open(config_file, "r") as f:
                        config = json.load(f)
                    
                    # パラメータ更新
                    current_conf = config.get("confidence", current_conf)
                    current_iou = config.get("iou", current_iou)
                    current_imgsz = config.get("imgsz", current_imgsz)
                    current_classes = config.get("classes", current_classes)
                    
                    # モデル変更チェック
                    new_model_size = config.get("model", current_model_size)
                    if new_model_size != current_model_size:
                        print(f"Reloading model: yolov8{new_model_size}.pt")
                        model = YOLO(f"yolov8{new_model_size}.pt", verbose=False)
                        current_model_size = new_model_size
                    
                    last_config_time = mtime
                    # print("Config updated")
            except Exception as e:
                print(f"Failed to load config: {e}")

        # 検出実行
        results = model.predict(
            frame,
            conf=current_conf,
            iou=current_iou,
            imgsz=current_imgsz,
            classes=current_classes,
            verbose=False,
        )

        # FPS計算
        frame_count += 1
        elapsed = time.time() - start_time
        if elapsed > 0:
            fps = frame_count / elapsed

        # 検出結果を描画
        detection_count = 0
        for result in results:
            for box in result.boxes:
                # バウンディングボックス
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # ラベル
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                conf = float(box.conf[0])
                label = f"{class_name} {conf:.2f}"

                # ラベル背景
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

                detection_count += 1

        # FPS・検出数表示
        info_text = f"FPS: {fps:.1f} | Objects: {detection_count}"
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # 設定情報表示
        settings_text = f"Model: yolov8{current_model_size} | Conf: {current_conf} | IoU: {current_iou}"
        cv2.putText(frame, settings_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # ウィンドウ表示
        cv2.imshow("Real-time Detection", frame)

        # キー入力
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # 'q' or ESC
            break

    # クリーンアップ
    cap.release()
    cv2.destroyAllWindows()
    print("Detection stopped")


if __name__ == "__main__":
    main()
