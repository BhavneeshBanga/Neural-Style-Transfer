import pandas as pd
from sklearn.model_selection import train_test_split       
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision.transforms import transforms
from PIL import Image
import numpy as np
import torchvision.models as models
from torchvision.utils import save_image

model = models.vgg19(pretrained = True).features
print(model)


