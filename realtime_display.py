"""
リアルタイム物体検出 OpenCV表示スクリプト
MCPサーバーから独立して実行される
"""

import argparse
import sys
import time
import json
import os
import numpy as np
from scipy.ndimage import gaussian_filter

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
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Model name")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IOU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--classes", type=int, nargs="+", default=None, help="Class IDs to detect")
    parser.add_argument("--heatmap", type=bool, default=False, help="Heatmap display")
    args = parser.parse_args()

    # モデルロード
    print(f"Loading model: {args.model}")
    model = YOLO(f"C:\\Users\\y1120\\MCP\\{args.model}", verbose=False)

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
    current_model = args.model
    current_conf = args.conf
    current_iou = args.iou
    current_imgsz = args.imgsz
    current_classes = args.classes
    current_heatmap = args.heatmap

    print("Press 'q' or ESC to quit")


    # Heatmap accumulator
    heatmap_map = None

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
                    current_heatmap = config.get("heatmap", current_heatmap)
                    
                    # モデル変更チェック
                    new_model = config.get("model", current_model)
                    if new_model != current_model:
                        print(f"Reloading model: {new_model}")
                        model = YOLO(f"{new_model}", verbose=False)
                        current_model = new_model
                    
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
        

# ===== Accumulate heatmap from detections =====
        if current_model == "yolov8n.pt":
            if current_heatmap:
                h, w = frame.shape[:2]
                if heatmap_map is None or heatmap_map.shape[:2] != (h, w):
                    heatmap_map = np.zeros((h, w), dtype=np.float32)
                else:
                    heatmap_map.fill(0)  # clear per frame
                
                for result in results:
                    for box in result.boxes:
                        score = float(box.conf[0])
                        if score < 0.3:   # confidence threshold（任意）
                            continue

                        bbox = box.xyxy[0]
                        x1, y1, x2, y2 = map(int, bbox)

                        w_box = x2 - x1
                        h_box = y2 - y1
                        if w_box <= 0 or h_box <= 0:
                            continue

                        cx = (x1 + x2) // 2
                        cy = (y1 + y2) // 2

                        # ----- Gaussian parameters -----
                        sigma_x = min(w_box / 2.0, 100)
                        sigma_y = min(h_box / 2.0, 100)

                        ksize_x = int(6 * sigma_x) | 1
                        ksize_y = int(6 * sigma_y) | 1

                        kx = cv2.getGaussianKernel(ksize_x, sigma_x)
                        ky = cv2.getGaussianKernel(ksize_y, sigma_y)
                        kernel = np.outer(ky, kx)
                        
                        # Normalize peak to score (so small objects don't dominate)
                        if kernel.max() > 0:
                            kernel = kernel / kernel.max() * score

                        kh, kw = kernel.shape

            # ----- ROI on heatmap -----
                        tx = cx - kw // 2
                        ty = cy - kh // 2

                        x_start = max(0, tx)
                        y_start = max(0, ty)
                        x_end = min(w, tx + kw)
                        y_end = min(h, ty + kh)

                        kx_start = x_start - tx
                        ky_start = y_start - ty
                        kx_end = kx_start + (x_end - x_start)
                        ky_end = ky_start + (y_end - y_start)

                        if x_end > x_start and y_end > y_start:
                            heatmap_map[y_start:y_end, x_start:x_end] = np.maximum(
                                heatmap_map[y_start:y_end, x_start:x_end],
                                kernel[ky_start:ky_end, kx_start:kx_end]
                            )

                        detection_count += 1


# ===== Visualize heatmap (ONLY ONCE per frame) =====
                if current_heatmap and heatmap_map is not None:
                    # Global smoothing to connect blobs
                    heatmap_smooth = gaussian_filter(heatmap_map, sigma=50) # Adjust sigma for connectivity
                    
                    max_val = heatmap_smooth.max()
                    if max_val > 0:
                        heatmap_norm = (heatmap_smooth / max_val * 255).astype(np.uint8)
                        heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
                        frame = cv2.addWeighted(frame, 0.4, heatmap_color, 0.6, 0)

            else:
                for box in result.boxes:
                    bbox = box.xyxy[0]
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    name = result.names[cls]
                    cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 255, 0), 2)
                    cv2.putText(frame, f"{name} {conf:.2f}", (int(bbox[0]), int(bbox[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    detection_count += 1
        elif current_model == "yolov8n-pose.pt" and result.keypoints:
            # COCO Keypoint connections
            skeleton = [
                (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
                (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16)
            ]
            for result in results:
                for pose in result.keypoints.xy:
                    # Draw points
                    for i in range(len(pose)):
                        if pose[i][0] == 0 and pose[i][1] == 0: continue
                        cv2.circle(frame, (int(pose[i][0]), int(pose[i][1])), 5, (0, 255, 0), -1)
                    
                    # Draw lines
                    for p1, p2 in skeleton:
                        if p1 < len(pose) and p2 < len(pose):
                            pt1 = (int(pose[p1][0]), int(pose[p1][1]))
                            pt2 = (int(pose[p2][0]), int(pose[p2][1]))
                            if pt1 != (0, 0) and pt2 != (0, 0):
                                cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
                                
                    detection_count += 1
        elif current_model == "yolov8n-seg.pt" and result.masks:
            for result in results:
                for mask in result.masks.xy:
                    cv2.fillPoly(frame, [mask.astype(int)], (0, 255, 0))
                    detection_count += 1
                

        # FPS・検出数表示
        info_text = f"FPS: {fps:.1f} | Objects: {detection_count}"
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # 設定情報表示
        settings_text = f"Model: {current_model} | Conf: {current_conf} | IoU: {current_iou}"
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
