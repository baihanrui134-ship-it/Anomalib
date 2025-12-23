import torch
import random
from torchvision.transforms import functional as F
from torchvision.transforms.functional import InterpolationMode


class TrainAugmentation:
    def __init__(
        self,
        brightness_jitter=0.05,  
        rotate_degree=1.0,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    ):
        self.brightness_jitter = brightness_jitter
        self.rotate_degree = rotate_degree
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
            # image: [C, H, W], float, [0,1]

            # 1️⃣ 随机旋转（小角度倾斜）
            if self.rotate_degree > 0:
                angle = random.uniform(
                    -self.rotate_degree,
                    self.rotate_degree
                )
                image = F.rotate(
                    image,
                    angle=angle,
                    interpolation=InterpolationMode.BILINEAR,
                    expand=False,
                    fill=0.0,   # 黑边，工业场景一般可接受
                )

            # 2️⃣ 小幅亮度扰动
            if self.brightness_jitter > 0:
                jitter = random.uniform(
                    1 - self.brightness_jitter,
                    1 + self.brightness_jitter,
                )
                image = (image * jitter).clamp(0, 1)

            # 3️⃣ 标准化
            image = (image - self.mean) / self.std
            return image