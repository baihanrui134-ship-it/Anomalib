# 1. Import required modules
from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore
from src.tools.visualize_heatmap import save_original_and_overlay_with_info
from src.augmentations.augmentation_eval import EvalAugmentation
# 2. Initialize the model and load weights
model = Patchcore()
engine = Engine()

# 3. Prepare test data
# You can use a single image or a folder of images
dataset = PredictDataset(
    path="E:/develop/code/anomalib/datasets/a_dataset/predict",
    #transform=EvalAugmentation(),
    image_size=(256, 256),
)

# 4. Get predictions
predictions = engine.predict(
    model=model,
    dataset=dataset,
    ckpt_path="E:/develop/code/anomalib/a_datasets_results/Patchcore/a_dataset/latest/weights/lightning/model.ckpt",
)

# 5. Access the results
if predictions is not None:
    for prediction in predictions:
        image_path = prediction.image_path[0]
        anomaly_map = prediction.anomaly_map  # Pixel-level anomaly heatmap
        pred_label = prediction.pred_label  # Image-level label (0: normal, 1: anomalous)
        pred_score = prediction.pred_score  # Image-level anomaly score

        THRESHOLD = 0.36529265046119636
        score = float(pred_score)
        if score >= THRESHOLD:
            pred_label = "NG"
        else:
            pred_label = "OK"


        save_original_and_overlay_with_info(
        image_path,
        anomaly_map,
        pred_label,
        pred_score,
        save_dir="E:/develop/code/anomalib/datasets/a_dataset/predict_results",
    )