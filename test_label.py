import nibabel as nib
import numpy as np

img = nib.load('data/raw/labelsTr/rtum001.nii.gz')
data = img.get_fdata()
print('Unique values in label:', np.unique(data))
