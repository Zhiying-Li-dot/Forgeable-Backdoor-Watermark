import torch

import contextual_loss as cl
import contextual_loss.functional as F
from torchvision import transforms
from PIL import Image

# torch.cuda.set_device(0)
device = torch.device("cpu")

# input features
img1 = torch.load("/data/zyli/forgeable/a.pt").to(device)
img2 = torch.load("/data/zyli/forgeable/b.pt").to(device)

# print(img1.min())

# contextual loss
criterion = cl.ContextualLoss()
loss = criterion(img1, img2)
print(loss)

# functional call
loss = F.contextual_loss(img1, img2, band_width=0.1, loss_type='cosine')
print(loss)
# comparing with VGG features
# if `use_vgg` is set, VGG model will be created inside of the criterion
criterion = cl.ContextualLoss(use_vgg=True, vgg_layer='relu5_4')
loss = criterion(img1, img2)
print(loss)
