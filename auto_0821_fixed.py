import cv2
import numpy as np
import torch
import threading
import time
from PIL import Image

# SAM2のインポートを試行（利用可能でない場合はエラーメッセージを表示）
try:
    from sam2.build_sam import build_sam2_video_predictor
    SAM2_AVAILABLE = True
except ImportError as e:
    print(f"警告: SAM2が利用できません: {e}")
    print("ThreadSafeCameraクラスのみ利用可能です")
    SAM2_AVAILABLE = False


class ThreadSafeCamera:
    """
    スレッドセーフなカメラクラス
    カメラアクセスとフレーム取得を安全に管理
    """
    def __init__(self, camera_index=4):
        self.camera_index = camera_index
        self.cap = None
        self.frame = None
        self.ret = False
        self.lock = threading.Lock()
        self.is_running = False
        self.thread = None
        
    def start(self):
        """カメラを開始"""
        with self.lock:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                raise RuntimeError(f"カメラ{self.camera_index}が見つかりません")
            
            self.is_running = True
            self.thread = threading.Thread(target=self._capture_frames)
            self.thread.daemon = True
            self.thread.start()
            print(f"カメラ{self.camera_index}を開始しました")
    
    def _capture_frames(self):
        """フレームキャプチャのバックグラウンド処理"""
        while self.is_running:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                with self.lock:
                    self.ret = ret
                    if ret:
                        self.frame = frame.copy()
            time.sleep(0.01)  # CPU使用率を下げるための小さな待機
    
    def read(self):
        """スレッドセーフなフレーム読み取り"""
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None
    
    def stop(self):
        """カメラを停止"""
        self.is_running = False
        if self.thread:
            self.thread.join()
        
        with self.lock:
            if self.cap:
                self.cap.release()
                self.cap = None
        print("カメラを停止しました")
    
    def is_opened(self):
        """カメラが開いているかチェック"""
        with self.lock:
            return self.cap and self.cap.isOpened()


class SAM2FloorSegmentation:
    """
    SAM2を使用した床面セグメンテーションクラス
    """
    def __init__(self, checkpoint_path="../checkpoints/sam2.1_hiera_tiny.pt", 
                 model_cfg="configs/sam2.1/sam2.1_hiera_t.yaml"):
        if not SAM2_AVAILABLE:
            raise ImportError("SAM2が利用できません。sam2パッケージをインストールしてください。")
            
        # デバイス設定
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用デバイス: {self.device}")
        
        # SAM2初期化
        self.sam2_checkpoint = checkpoint_path
        self.model_cfg = model_cfg
        self.predictor = build_sam2_video_predictor(model_cfg, checkpoint_path, device=self.device)
        
        # モデルが期待する画像サイズ
        self.expected_size = (1024, 1024)
        
        # セグメンテーション用パラメータ
        self.ann_obj_id = 1
        self.points = np.array([[400, 900], [600, 900]], dtype=np.float32)  # 床面を示すポイント
        self.labels = np.array([1, 1], np.int32)  # 正のラベル
    
    def draw_axes(self, frame):
        """座標軸を描画"""
        height, width, _ = frame.shape
        cv2.line(frame, (0, height // 2), (width, height // 2), (255, 255, 255), 1)
        cv2.line(frame, (width // 2, 0), (width // 2, height), (255, 255, 255), 1)
    
    def show_points(self, frame, coords, labels, marker_size=15):
        """ポイントマーカーを表示"""
        pos_points = coords[labels == 1]
        neg_points = coords[labels == 0]
        
        for point in pos_points:
            x, y = int(point[0]), int(point[1])
            cv2.drawMarker(frame, (x, y), (0, 255, 0), cv2.MARKER_STAR, marker_size, 2)
            cv2.putText(frame, f"({x}, {y})", (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        for point in neg_points:
            x, y = int(point[0]), int(point[1])
            cv2.drawMarker(frame, (x, y), (0, 0, 255), cv2.MARKER_STAR, marker_size, 2)
            cv2.putText(frame, f"({x}, {y})", (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    def apply_segmentation_overlay(self, frame, mask, fg_color=(0, 255, 0), bg_color=(255, 0, 0), alpha=0.5):
        """セグメンテーション結果をオーバーレイ表示（セグメント：緑、非対象：青）"""
        mask = mask.astype(np.uint8)
        fg_overlay = np.full_like(frame, fg_color, dtype=np.uint8)
        bg_overlay = np.full_like(frame, bg_color, dtype=np.uint8)
        
        output = frame.copy()
        output[mask > 0] = cv2.addWeighted(fg_overlay[mask > 0], alpha, frame[mask > 0], 1 - alpha, 0)
        output[mask == 0] = cv2.addWeighted(bg_overlay[mask == 0], alpha, frame[mask == 0], 1 - alpha, 0)
        return output
    
    def process_frame(self, frame):
        """フレームを処理してセグメンテーション結果を返す"""
        # フレームをリサイズ
        resized_frame = cv2.resize(frame, self.expected_size)
        rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        tensor_image = torch.from_numpy(np.array(pil_image)).permute(2, 0, 1).to(self.device).float() / 255.0
        
        # 毎フレーム inference_state を再生成（リセット）
        inference_state = {
            "obj_id_to_idx": {},
            "obj_idx_to_id": {},
            "point_inputs_per_obj": {},
            "mask_inputs_per_obj": {},
            "output_dict_per_obj": {},
            "temp_output_dict_per_obj": {},
            "frames_tracked_per_obj": {},
            "video_height": self.expected_size[1],
            "video_width": self.expected_size[0],
            "device": self.device,
            "storage_device": self.device,
            "cached_features": {},
            "images": {0: tensor_image},
            "num_frames": 1,
            "constants": {
                "pos_enc_size": 256,
                "other_constant": 42
            }
        }
        
        try:
            _, _, out_mask_logits = self.predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=0,
                obj_id=self.ann_obj_id,
                points=self.points,
                labels=self.labels,
            )
        except AssertionError as e:
            print(f"Assertion error: {e}")
            return None, resized_frame
        
        # maskを2Dに変換
        mask_raw = out_mask_logits[0]
        mask = mask_raw.squeeze().cpu().numpy() if mask_raw.ndim == 3 else mask_raw.cpu().numpy()
        mask = (mask > 0.0).astype(np.uint8)
        
        # 結果を可視化
        segmented_frame = self.apply_segmentation_overlay(resized_frame, mask)
        self.draw_axes(segmented_frame)
        self.show_points(segmented_frame, self.points, self.labels)
        
        return mask, segmented_frame


def main():
    """メイン処理"""
    print("SAM2床面セグメンテーション with ThreadSafeCamera")
    print("終了は 'q' を押してください。")
    
    # ThreadSafeCameraを初期化
    camera = ThreadSafeCamera(camera_index=4)
    
    # SAM2が利用可能な場合のみセグメンテーションを初期化
    segmentation = None
    if SAM2_AVAILABLE:
        try:
            segmentation = SAM2FloorSegmentation()
        except Exception as e:
            print(f"SAM2の初期化に失敗: {e}")
            print("ThreadSafeCameraのみで動作します")
    
    try:
        # カメラ開始
        camera.start()
        
        # 少し待ってからフレーム処理開始
        time.sleep(1)
        
        while True:
            # フレーム取得
            ret, frame = camera.read()
            if not ret or frame is None:
                print("フレーム取得に失敗")
                time.sleep(0.1)
                continue
            
            if segmentation:
                # セグメンテーション処理
                mask, segmented_frame = segmentation.process_frame(frame)
                
                if mask is not None:
                    # 元のフレームもリサイズして表示
                    original_resized = cv2.resize(frame, segmentation.expected_size)
                    
                    # 結果表示
                    cv2.imshow("Original Frame", original_resized)
                    cv2.imshow("Segmented Frame", segmented_frame)
            else:
                # SAM2なしの場合は元のフレームのみ表示
                cv2.imshow("Camera Frame", frame)
            
            # 'q'キーで終了
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        print(f"エラーが発生しました: {e}")
    
    finally:
        # リソースのクリーンアップ
        camera.stop()
        cv2.destroyAllWindows()
        print("プログラムを終了しました")


if __name__ == "__main__":
    main()