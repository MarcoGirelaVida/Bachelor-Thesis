# -- sistema y gestión de archivos -- #
import os
import glob # para encontrar rutas de imágenes
import gc # recolector de basura (para la RAM)
import pandas as pd

# -- cálculo -- #
import numpy as np
import math
import random
from sklearn.model_selection import KFold

# -- lectura de datos -- #
import nibabel as nib

# -- gráficas -- #
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors # para los colores en las gráficas
                                    # de cada clase
import plotly.graph_objects as go   # para el gráfico 3D del TAC entero

# -- pytorch -- #
import torch

# -- monai -- #
from monai.networks.nets import UNet # modelo a probar
from monai.networks.nets import AttentionUnet # modelo a probar
from monai.networks.nets import BasicUNet # v net

from monai.losses import DiceLoss # función de pérdida
from monai.losses import DiceCELoss # dice + cross entropy + pesos

from monai.metrics import DiceMetric # función de evaluación

from monai.inferers import sliding_window_inference # para la attention-net con trozos
                                                     # permite trocear parches pequeños y pasarlos por la red

# para la carga de datos y desempaquetar datos (con decollate_batch)
from monai.data import CacheDataset, Dataset, DataLoader, decollate_batch

from monai.networks.layers import Norm # para capas de normalización

from monai.utils import set_determinism # para la reproducibilidad

from monai.networks.utils import one_hot # codificación de etiquetas one-hot
                                         # tipico de segmentación

from monai.transforms import LoadImage # carga imágenes

from monai.transforms import MapTransform, Resize

from monai.data import PersistentDataset
import shutil
from monai.bundle import download
from torch.cuda.amp import GradScaler, autocast
from monai.networks.nets import SegResNet

import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import ipywidgets as widgets
from IPython.display import display, clear_output

# Transformaciones para el preprocesamiento de datos
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRanged, CropForegroundd, RandCropByPosNegLabeld,
    ToTensord, RandFlipd, RandRotate90d, SpatialPadd, RandScaleIntensityd,
    RandGaussianNoised, RandShiftIntensityd
)

from google.colab import drive


drive.mount('/content/drive')
dir_imagenes = '/content/drive/MyDrive/TFG-data/data/imagesTr'
dir_labels   = '/content/drive/MyDrive/TFG-data/data/labelsTr'
dir_test_imagenes = '/content/drive/MyDrive/TFG-data/data/imagesTs'
dir_test_labels   = '/content/drive/MyDrive/TFG-data/data/labelsTs'
train_images = sorted(glob.glob(os.path.join(dir_imagenes, "*.nii.gz")))
train_labels = sorted(glob.glob(os.path.join(dir_labels, "*.nii.gz")))
test_images = sorted(glob.glob(os.path.join(dir_test_imagenes, "*.nii.gz")))
test_labels = sorted(glob.glob(os.path.join(dir_test_labels, "*.nii.gz")))
dict_train_data = [{'image': img, 'label': lbl} for img, lbl in zip(train_images, train_labels)]
dict_test_data = [{'image': img, 'label': lbl} for img, lbl in zip(test_images, test_labels)]
dict_train_data = sorted(dict_train_data, key=lambda x: x['image'])
dict_test_data = sorted(dict_test_data, key=lambda x: x['image'])

global_seed = 42
set_determinism(seed=global_seed)
def get_fold(data_list : list, fold : int, num_folds=5, seed=global_seed):
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=seed)
    
    for i, (train_idx, val_idx) in enumerate(kf.split(data_list)):
        if i == fold:
            np_data = np.array(data_list)
            train_files = np_data[train_idx].tolist()
            val_files = np_data[val_idx].tolist()
            return train_files, val_files
            
    raise ValueError(f"Fold {fold} fuera de rango para {num_folds} pliegues.")
