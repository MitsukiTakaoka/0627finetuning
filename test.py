import cv2
import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor

# デバイス設定
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# SAM2初期化
sam2_checkpoint = "../checkpoints/sam2.1_hiera_tiny.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint, device=device)

# モデルが期待する画像サイズ
expected_size = (1024, 1024)

# 軸描画
def draw_axes(frame):
    height, width, _ = frame.shape
    cv2.line(frame, (0, height // 2), (width, height // 2), (255, 255, 255), 1)
    cv2.line(frame, (width // 2, 0), (width // 2, height), (255, 255, 255), 1)

# 星マーカー表示
def show_points(frame, coords, labels, marker_size=15):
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

# セグメント：緑、非対象：青
def apply_segmentation_overlay(frame, mask, fg_color=(0, 255, 0), bg_color=(255, 0, 0), alpha=0.5):
    mask = mask.astype(np.uint8)
    fg_overlay = np.full_like(frame, fg_color, dtype=np.uint8)
    bg_overlay = np.full_like(frame, bg_color, dtype=np.uint8)

    output = frame.copy()
    output[mask > 0] = cv2.addWeighted(fg_overlay[mask > 0], alpha, frame[mask > 0], 1 - alpha, 0)
    output[mask == 0] = cv2.addWeighted(bg_overlay[mask == 0], alpha, frame[mask == 0], 1 - alpha, 0)
    return output

# カメラ起動
cap = cv2.VideoCapture(4)
if not cap.isOpened():
    print("カメラが見つかりません")
    exit()
print("カメラストリームを開始します。終了は 'q' を押してください。")

ann_obj_id = 1
points = np.array([[400, 900], [600, 900]], dtype=np.float32)
labels = np.array([1, 1], np.int32)

while True:
    ret, frame = cap.read()
    if not ret:
        print("フレーム取得に失敗")
        break

    resized_frame = cv2.resize(frame, expected_size)
    rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    tensor_image = torch.from_numpy(np.array(pil_image)).permute(2, 0, 1).to(device).float() / 255.0

    # 🔁 毎フレーム inference_state を再生成（リセット）
    inference_state = {
        "obj_id_to_idx": {},
        "obj_idx_to_id": {},
        "point_inputs_per_obj": {},
        "mask_inputs_per_obj": {},
        "output_dict_per_obj": {},
        "temp_output_dict_per_obj": {},
        "frames_tracked_per_obj": {},
        "video_height": expected_size[1],
        "video_width": expected_size[0],
        "device": device,
        "storage_device": device,
        "cached_features": {},
        "images": {0: tensor_image},
        "num_frames": 1,
        "constants": {
            "pos_enc_size": 256,
            "other_constant": 42
        }
    }

    try:
        _, _, out_mask_logits = predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=ann_obj_id,
            points=points,
            labels=labels,
        )
    except AssertionError as e:
        print(f"Assertion error: {e}")
        break

    # mask を 2D に変換
    mask_raw = out_mask_logits[0]
    mask = mask_raw.squeeze().cpu().numpy() if mask_raw.ndim == 3 else mask_raw.cpu().numpy()
    mask = (mask > 0.0).astype(np.uint8)

    # 結果を可視化
    segmented_frame = apply_segmentation_overlay(resized_frame, mask)
    draw_axes(segmented_frame)
    show_points(segmented_frame, points, labels)

    cv2.imshow("Original Frame", resized_frame)
    cv2.imshow("Segmented Frame", segmented_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
