import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def save_original_and_overlay_with_info(
    image_path,
    anomaly_map,
    pred_label,
    pred_score,
    save_dir,
):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. 读原图
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 2. anomaly map
    heatmap = anomaly_map.squeeze().cpu().numpy()
    heatmap_norm = cv2.normalize(
        heatmap, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    heatmap_color = cv2.resize(
        heatmap_color, (image.shape[1], image.shape[0])
    )

    # 3. overlay
    overlay = cv2.addWeighted(image, 0.65, heatmap_color, 0.35, 0)

    # ===== 文本信息 =====
    label_text = pred_label          # 已经是 "NG" / "OK"
    score_value = float(pred_score)  # 已经是 float
    text = f"{label_text} | score = {score_value:.3f}"
    text_color = "red" if label_text == "NG" else "lime"

    # 4. 画整张结果图（不 show）
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title("Anomaly Overlay")
    axes[1].axis("off")

    axes[1].text(
        20,
        80,
        text,
        color=text_color,
        fontsize=16,
        fontweight="bold",
        bbox=dict(facecolor="black", alpha=0.6, pad=6),
    )

    plt.tight_layout()

    # 5. 保存整张 figure
    filename = Path(image_path).stem
    save_name = f"{filename}_{label_text}_{score_value:.3f}.jpg"
    save_path = save_dir / save_name

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)   # 🔑 非常重要：不弹窗、不占内存

    print(f"Saved result to: {save_path}")
