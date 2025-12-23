from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.data import Folder
from anomalib.visualization import Visualizer
from src.augmentations.augmentation_train import TrainAugmentation
from src.augmentations.augmentation_eval import EvalAugmentation

def main():
    
    train_aug = TrainAugmentation(brightness_jitter=0.01)
    eval_aug = EvalAugmentation()

    datamodule = Folder(
        name="a_dataset",
        root="./datasets/a_dataset",
        normal_dir="good",
        abnormal_dir="defect",
        
        train_batch_size=4,  
        eval_batch_size=4,
        num_workers=2,

        #train_augmentations=train_aug,
        #val_augmentations=eval_aug,
        #test_augmentations=eval_aug,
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
    result = engine.test(datamodule=datamodule, model=model)

    print(result)

if __name__ == "__main__":
    main()