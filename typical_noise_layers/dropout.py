import torch
import torch.nn as nn
import numpy as np

class Dropout(nn.Module):
    """
    Drops random pixels from the noised image and substitues them with the pixels from the cover image
    """
    def __init__(self, keep_ratio_range):
        super(Dropout, self).__init__()
        self.keep_min = keep_ratio_range[0]
        self.keep_max = keep_ratio_range[1]


    # def forward(self, noised_and_cover):
    #     n_a_c = [noised_and_cover[0].clone(), noised_and_cover[1].clone()]

    #     noised_image = n_a_c[0]
    #     cover_image = n_a_c[1]

    #     mask_percent = np.random.uniform(self.keep_min, self.keep_max)# random number in [min,max]

    #     mask = np.random.choice([0.0, 1.0], noised_image.shape[2:], p=[1 - mask_percent, mask_percent])
    #     mask_tensor = torch.tensor(mask, device=noised_image.device, dtype=torch.float)
    #     # mask_tensor.unsqueeze_(0)
    #     # mask_tensor.unsqueeze_(0)
    #     mask_tensor = mask_tensor.expand_as(noised_image)
    #     noised_image = noised_image * mask_tensor + cover_image * (1-mask_tensor)
    #     return [noised_image, cover_image]
    
    def forward(self, noised_and_cover):
        img = noised_and_cover[0].clone()
        mask_percent = np.random.uniform(self.keep_min, self.keep_max)# random number in [min,max]
        # img: (B, C, H, W)
        mask = (
            torch.rand(img.shape[0], img.shape[2], img.shape[3], device=img.device)
            > mask_percent
        )
        mask = mask.float().unsqueeze(1)
        return [img * mask, img * mask]


