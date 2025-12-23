from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.data import Folder
from anomalib.visualization import Visualizer
import albumentations as A


def main():


    datamodule = Folder(
        name="a_dataset",
        root="./datasets/a_dataset",
        normal_dir="good",
        abnormal_dir="defect",
    )    

    # 3. Initialize the model
    # Patchcore is a good choice for beginners
    model = Patchcore()

    engine = Engine(
        accelerator="gpu",
        devices=1,
        default_root_dir="a_datasets_results",  
    )

    # Train the model
    engine.fit(datamodule=datamodule, model=model)

    # 6. Test the model performance
    engine.test(datamodule=datamodule, model=model)


if __name__ == "__main__":
    main()