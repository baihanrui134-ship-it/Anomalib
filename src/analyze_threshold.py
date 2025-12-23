from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.data import PredictDataset
import numpy as np
from src.augmentations.augmentation_eval import EvalAugmentation

CKPT_PATH = (
    "a_datasets_results/Patchcore/a_dataset/latest/weights/lightning/model.ckpt"
)

GOOD_DIR = "./datasets/a_dataset/good"
DEFECT_DIR = "./datasets/a_dataset/defect"


def collect_scores(image_dir, engine, model):
    dataset = PredictDataset(
        path=image_dir,
        #transform=EvalAugmentation(),
        image_size=(256, 256),
    )

    predictions = engine.predict(
        model=model,
        dataset=dataset,
        ckpt_path=CKPT_PATH,
    )

    scores = []

    for p in predictions:
        score = float(p.pred_score)
        scores.append(score)

    return scores


def main():
    model = Patchcore()
    engine = Engine(accelerator="gpu", devices=1)

    # 1. 分别算 good / defect 的 score
    scores_good = collect_scores(GOOD_DIR, engine, model)
    scores_defect = collect_scores(DEFECT_DIR, engine, model)

    # 2. 基本检查
    print("\n===== SCORE COUNT =====")
    print("GOOD  :", len(scores_good))
    print("DEFECT:", len(scores_defect))

    if len(scores_good) == 0 or len(scores_defect) == 0:
        raise RuntimeError("good 或 defect 为空，路径不对")

    # 3. 分布统计
    print("\n===== SCORE STATISTICS =====")
    print("GOOD   min / max:", min(scores_good), max(scores_good))
    print("DEFECT min / max:", min(scores_defect), max(scores_defect))

    print("\nGOOD   mean / std:", np.mean(scores_good), np.std(scores_good))
    print("DEFECT mean / std:", np.mean(scores_defect), np.std(scores_defect))

    # 4. 阈值候选
    threshold_mid = (max(scores_good) + min(scores_defect)) / 2
    threshold_p99 = np.percentile(scores_good, 99)

    print("\n===== THRESHOLD CANDIDATES =====")
    print("Mid threshold (max_good & min_defect):", threshold_mid)
    print("99% good percentile threshold:", threshold_p99)


if __name__ == "__main__":
    main()
