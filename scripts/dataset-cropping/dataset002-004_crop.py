#Dataset 002 used threashold -500
import os
import numpy as np
import nibabel as nib
from scipy.ndimage import binary_fill_holes, label
from tqdm import tqdm
import argparse

def get_body_bounding_box(image_data, threshold=0):
    # 1. Threshold
    mask = image_data > threshold
    
    # 2. Largest connected component
    labeled_mask, num_features = label(mask)
    if labeled_mask.max() == 0:
        # Fallback if empty
        return 0, image_data.shape[0], 0, image_data.shape[1], 0, image_data.shape[2]
        
    largest_cc = np.argmax(np.bincount(labeled_mask.flat)[1:]) + 1
    body_mask = (labeled_mask == largest_cc)
    
    # 3. Fill holes (protects internal structures like bowel gas)
    body_mask = binary_fill_holes(body_mask)
    
    # 4. Get bounding box
    coords = np.argwhere(body_mask)
    x_min, y_min, z_min = coords.min(axis=0)
    x_max, y_max, z_max = coords.max(axis=0) + 1 # +1 for slicing
    
    return x_min, x_max, y_min, y_max, z_min, z_max

def crop_nifti(img, bbox):
    x_min, x_max, y_min, y_max, z_min, z_max = bbox
    
    # Crop the data
    cropped_data = img.get_fdata()[x_min:x_max, y_min:y_max, z_min:z_max]
    
    # Adjust the affine matrix to reflect the new origin
    affine = img.affine.copy()
    new_origin = affine.dot([x_min, y_min, z_min, 1.0])
    affine[:3, 3] = new_origin[:3]
    
    # Create new image
    cropped_img = nib.Nifti1Image(cropped_data.astype(img.get_data_dtype()), affine, img.header)
    return cropped_img

def process_dataset(raw_dir, output_dir):
    print(f"Creating cropped dataset in {output_dir}...")
    
    subdirs = ['imagesTr', 'labelsTr', 'imagesTs', 'labelsTs']
    for subdir in subdirs:
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)
        
    images_tr_dir = os.path.join(raw_dir, 'imagesTr')
    labels_tr_dir = os.path.join(raw_dir, 'labelsTr')
    images_ts_dir = os.path.join(raw_dir, 'imagesTs')
    labels_ts_dir = os.path.join(raw_dir, 'labelsTs')
    
    # 1. Process Training Data
    if os.path.exists(images_tr_dir):
        files = [f for f in sorted(os.listdir(images_tr_dir)) if f.endswith('.nii.gz')]
        for f in tqdm(files, desc="Cropping Training Data"):
            if os.path.exists(os.path.join(output_dir, 'imagesTr', f.replace('.nii.gz', '_0000.nii.gz'))) and os.path.exists(os.path.join(output_dir, 'labelsTr', f.replace('.nii.gz', '_0000.nii.gz'))):
                print(f"Skipping {f} as it is already processed.")
                continue  # Skip if already processed
            print(f"Processing {f}...")
            img_path = os.path.join(images_tr_dir, f)
            lbl_path = os.path.join(labels_tr_dir, f)
            
            img = nib.load(img_path)
            bbox = get_body_bounding_box(img.get_fdata())
            
            # Crop image
            cropped_img = crop_nifti(img, bbox)
            # Add the _0000 suffix required by nnunet to the names
            nib.save(cropped_img, os.path.join(output_dir, 'imagesTr', f.replace('.nii.gz', '_0000.nii.gz')))
            
            # Crop label if exists
            if os.path.exists(lbl_path):
                lbl = nib.load(lbl_path)
                cropped_lbl = crop_nifti(lbl, bbox)
                nib.save(cropped_lbl, os.path.join(output_dir, 'labelsTr', f.replace('.nii.gz', '_0000.nii.gz')))
                
    # 2. Process Test Data
    if os.path.exists(images_ts_dir):
        files = [f for f in sorted(os.listdir(images_ts_dir)) if f.endswith('.nii.gz')]
        for f in tqdm(files, desc="Cropping Test Data"):
            if os.path.exists(os.path.join(output_dir, 'imagesTs', f.replace('.nii.gz', '_0000.nii.gz'))) and os.path.exists(os.path.join(output_dir, 'labelsTs', f.replace('.nii.gz', '_0000.nii.gz'))):
                print(f"Skipping {f} as it is already processed.")
                continue  # Skip if already processed
            print(f"Processing {f}...")
            img_path = os.path.join(images_ts_dir, f)
            lbl_path = os.path.join(labels_ts_dir, f)
            
            img = nib.load(img_path)
            bbox = get_body_bounding_box(img.get_fdata())

            cropped_img = crop_nifti(img, bbox)
            nib.save(cropped_img, os.path.join(output_dir, 'imagesTs', f.replace('.nii.gz', '_0000.nii.gz')))

            # Crop matching test label with the SAME body bbox (if GT exists)
            if os.path.exists(lbl_path):
                lbl = nib.load(lbl_path)
                cropped_lbl = crop_nifti(lbl, bbox)
                nib.save(cropped_lbl, os.path.join(output_dir, 'labelsTs', f.replace('.nii.gz', '_0000.nii.gz')))
            
    print("Dataset successfully cropped and saved.")

if __name__ == "__main__":

    argument_parser = argparse.ArgumentParser(description="Crop NIfTI dataset to body bounding box.")
    argument_parser.add_argument("--raw_dir", type=str, default="/mnt/homeGPU/mgirela/TFG/data/raw", help="Path to the raw dataset directory.")
    argument_parser.add_argument("--output_dir", type=str, help="Path to the output cropped dataset directory.")
    args = argument_parser.parse_args()

    RAW_DIR = args.raw_dir
    OUTPUT_DIR = args.output_dir
    process_dataset(RAW_DIR, OUTPUT_DIR)