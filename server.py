"""
Real-time Object Detection MCP Server
YOLOv8を使用したリアルタイム物体検出MCPサーバー
"""

import json
import logging
import os
import subprocess
import sys
from typing import Optional
import cv2
from mcp.server.fastmcp import FastMCP
from ultralytics import YOLO

# ログ設定（stdoutへの出力を避ける）
logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler("mcp_server.log")])
logger = logging.getLogger(__name__)

# MCPサーバー初期化
mcp = FastMCP("object-detection")


class DetectionServer:
    """物体検出サーバーの状態管理クラス"""

    def __init__(self):
        self.model: str = ""
        self.camera: Optional[cv2.VideoCapture] = None
        self.camera_id: int = 0

        # 検出パラメータ
        self.confidence: float = 0.25
        self.iou: float = 0.45
        self.classes: Optional[list[int]] = None  # None = 全クラス
        self.imgsz: int = 640
        self.heatmap: bool = False

        # 最新の検出結果
        self.latest_result: Optional[dict] = None
        self.is_running: bool = False

        # リアルタイム検出用
        self._config_file = os.path.join(os.path.dirname(__file__), "camera_config.json")
        self._last_config_time = 0
        # 初期ロード
        self._load_config()

    def _load_config(self):
        """設定ファイルからパラメータを読み込む"""
        if not os.path.exists(self._config_file):
            return

        try:
            mtime = os.path.getmtime(self._config_file)
            if mtime <= self._last_config_time:
                return

            with open(self._config_file, "r") as f:
                config = json.load(f)

            # パラメータ更新
            self.confidence = config.get("confidence", self.confidence)
            self.iou = config.get("iou", self.iou)
            self.classes = config.get("classes", self.classes)
            self.imgsz = config.get("imgsz", self.imgsz)
            self.heatmap = config.get("heatmap", self.heatmap)
            # モデル変更チェック
            new_model = config.get("model", self.model)
            if new_model != self.model:
                self.model = new_model


            self._last_config_time = mtime
        except Exception as e:
            logger.error(f"Failed to load config: {e}")

    def _update_config(self):
        """現在の設定をJSONファイルに保存"""
        config = {
            "model": self.model,
            "confidence": self.confidence,
            "iou": self.iou,
            "classes": self.classes,
            "imgsz": self.imgsz,
            "heatmap": self.heatmap,
            "camera_id": self.camera_id
        }
        try:
            with open(self._config_file, "w") as f:
                json.dump(config, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save config: {e}")


    def get_class_names(self) -> dict[int, str]:
        """検出可能なクラス名一覧を取得"""
        if self.model is None:
            try:
                self.model = YOLO(f"{self.model}")
            except Exception as e:
                logger.error(f"Failed to load model for class names: {e}")
                return {}

        return self.model.names





# グローバルインスタンス
server = DetectionServer()


# ==================== Tools ====================



@mcp.tool()
def launch_realtime_display(
    camera_id: int = 0,
    model: str = "yolov8n.pt",
    confidence: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    classes: list[int] | None = None,
    heatmap: bool = False,
) -> str:
    """
    リアルタイム物体検出ウィンドウを起動します。
    別ウィンドウでカメラ映像と検出結果を表示します。

    Args:
        camera_id: カメラID（デフォルト: 0）
        model_size: モデルサイズ n/s/m/l/x（デフォルト: n）
        confidence: 信頼度閾値（デフォルト: 0.25）
        iou: IoU閾値（デフォルト: 0.45）
        imgsz: 入力画像サイズ（デフォルト: 640）
        classes: 検出するクラスIDのリスト（None=全クラス）

    Returns:
        起動結果メッセージ
    """
    script_path = os.path.join(os.path.dirname(__file__), "realtime_display.py")
    
    if not os.path.exists(script_path):
        return json.dumps({"error": f"スクリプトが見つかりません: {script_path}"})

    cmd = [
        sys.executable,
        script_path,
        "--camera", str(camera_id),
        "--model", model,
        "--conf", str(confidence),
        "--iou", str(iou),
        "--imgsz", str(imgsz),
        "--heatmap", str(heatmap),
    ]

    if classes:
        cmd.append("--classes")
        cmd.extend([str(c) for c in classes])

    try:
        # サブプロセスとして起動（非ブロッキング）
        subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_CONSOLE)
        server.is_running = True
        return f"リアルタイム検出ウィンドウを起動しました（カメラ: {camera_id}, モデル: {model}）\n'q' または ESC キーで終了できます。"
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def set_confidence(value: float) -> str:
    """
    信頼度閾値を設定します。

    Args:
        value: 信頼度閾値（0.0〜1.0）

    Returns:
        設定結果メッセージ
    """
    if not 0.0 <= value <= 1.0:
        return "エラー: 値は0.0〜1.0の範囲で指定してください"
    server.confidence = value
    server._update_config()
    return f"信頼度閾値を {value} に設定しました"


@mcp.tool()
def set_iou(value: float) -> str:
    """
    NMS IoU閾値を設定します。

    Args:
        value: IoU閾値（0.0〜1.0）

    Returns:
        設定結果メッセージ
    """
    if not 0.0 <= value <= 1.0:
        return "エラー: 値は0.0〜1.0の範囲で指定してください"
    server.iou = value
    server._update_config()
    return f"IoU閾値を {value} に設定しました"


@mcp.tool()
def set_model(model: str) -> str:
    """
    YOLOv8モデルを変更します。

    Args:
        model: モデル名

    Returns:
        設定結果メッセージ
    """
    valid_models = ["yolov8n.pt", "yolov8n-pose.pt", "yolov8n-seg.pt"]
    if model not in valid_models:
        return f"エラー: 有効なモデルは {valid_models} です"
    server.model = model
    server._update_config()
    return f"モデルを {model} に変更しました"


@mcp.tool()
def set_classes(class_ids: list[int] | None) -> str:
    """
    検出対象クラスを設定します。

    Args:
        class_ids: 検出するクラスIDのリスト（None=全クラス）
                   例: [0] は人のみ、[0, 2, 3] は人・車・バイクのみ

    Returns:
        設定結果メッセージ
    """
    server.classes = class_ids
    if class_ids is None:
        server._update_config()
        return "全クラスを検出対象に設定しました"
    server._update_config()
    return f"クラス {class_ids} を検出対象に設定しました"


@mcp.tool()
def set_imgsz(size: int) -> str:
    """
    入力画像サイズを設定します。

    Args:
        size: 画像サイズ（320, 480, 640, 1280など）

    Returns:
        設定結果メッセージ
    """
    valid_sizes = [320, 480, 640, 800, 1024, 1280]
    if size not in valid_sizes:
        return f"警告: 推奨サイズは {valid_sizes} です。{size} を設定します。"
    server.imgsz = size
    server._update_config()
    return f"入力画像サイズを {size} に設定しました"

@mcp.tool()
def set_heatmap(value: bool) -> str:
    """
    ヒートマップ表示を設定します。

    Args:
        value: ヒートマップ表示の有無

    Returns:
        設定結果メッセージ
    """
    server.heatmap = value
    server._update_config()
    return f"ヒートマップ表示を {value} に設定しました"

@mcp.tool()
def get_parameters() -> str:
    """
    現在の検出パラメータを取得します。

    Returns:
        パラメータのJSON文字列
    """
    params = {
        "model": server.model,
        "confidence": server.confidence,
        "iou": server.iou,
        "classes": server.classes,
        "imgsz": server.imgsz,
        "heatmap": server.heatmap,
        "camera_id": server.camera_id,
        "is_running": server.is_running,
    }
    return json.dumps(params, ensure_ascii=False, indent=2)




# ==================== Resources ====================





@mcp.resource("detection://classes")
def get_available_classes() -> str:
    """検出可能なクラス一覧を取得"""
    class_names = server.get_class_names()
    return json.dumps(class_names, ensure_ascii=False, indent=2)


@mcp.resource("detection://status")
def get_status() -> str:
    """サーバーステータスを取得"""
    status = {
        "model": server.model,
        "camera_running": server.is_running,
        "camera_id": server.camera_id,
    }
    return json.dumps(status, ensure_ascii=False, indent=2)


# ==================== Main ====================


if __name__ == "__main__":
    # MCPサーバーを起動
    mcp.run()
