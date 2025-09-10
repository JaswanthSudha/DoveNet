from PIL import Image
import glob
import os
# Define the source directories for your original custom data
# You will need to replace these with the actual paths to your images and masks
original_composite_dir = 'custom_data/composite_images'
original_real_dir = 'custom_data/real_images'
original_masks_dir = 'custom_data/masks'

# Define the target directories (created in the previous step)
custom_data_root = 'custom_data'
composite_dir = os.path.join(custom_data_root, 'composite_images')
real_dir = os.path.join(custom_data_root, 'real_images')
masks_dir = os.path.join(custom_data_root, 'masks')

target_size = (256, 256)

# Process composite images
for img_path in glob.glob(os.path.join(original_composite_dir, '*.*')):
    try:
        img = Image.open(img_path).convert('RGB')
        img_resized = img.resize(target_size)
        filename = os.path.basename(img_path)
        img_resized.save(os.path.join(composite_dir, filename))
        print(f"Processed composite image: {filename}")
    except Exception as e:
        print(f"Error processing composite image {img_path}: {e}")

# Process real images
# This assumes real image filenames correspond directly to composite image filenames
for img_path in glob.glob(os.path.join(original_real_dir, '*.*')):
    try:
        img = Image.open(img_path).convert('RGB')
        img_resized = img.resize(target_size)
        filename = os.path.basename(img_path)
        # Adjust filename based on dataset script logic if necessary
        # For this example, we assume direct filename correspondence
        img_resized.save(os.path.join(real_dir, filename))
        print(f"Processed real image: {filename}")
    except Exception as e:
        print(f"Error processing real image {img_path}: {e}")

# Process masks
# This assumes mask filenames correspond directly to composite image filenames
for mask_path in glob.glob(os.path.join(original_masks_dir, '*.*')):
    try:
        # Open as grayscale ('L') and convert to '1' for binary mask
        mask = Image.open(mask_path).convert('L')
        mask_resized = mask.resize(target_size)
        filename = os.path.basename(mask_path)
        # Adjust filename based on dataset script logic if necessary
        # For this example, we assume direct filename correspondence and save as PNG
        mask_resized.save(os.path.join(masks_dir, os.path.splitext(filename)[0] + '.png'))
        print(f"Processed mask: {filename}")
    except Exception as e:
        print(f"Error processing mask {mask_path}: {e}")

print("Finished processing custom data.")