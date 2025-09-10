#!/usr/bin/env python3
"""
Test script for custom DoveNet inference with your own data
"""

import os
import sys
import torch
from PIL import Image
import numpy as np

# Add DoveNet to path
sys.path.append('DoveNet')

from DoveNet.custom_inference import CustomDoveNetInference

def create_sample_data():
    """
    Create sample composite image and mask for testing
    """
    print("Creating sample data for testing...")
    
    # Create output directories
    os.makedirs('test_data', exist_ok=True)
    os.makedirs('test_data/composite', exist_ok=True)
    os.makedirs('test_data/mask', exist_ok=True)
    os.makedirs('test_data/output', exist_ok=True)
    
    # Create a simple composite image (red square on blue background)
    composite = np.zeros((256, 256, 3), dtype=np.uint8)
    composite[:, :] = [0, 0, 255]  # Blue background
    composite[100:150, 100:150] = [255, 0, 0]  # Red square
    
    # Create corresponding mask (white where the red square is)
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[100:150, 100:150] = 255
    
    # Save images
    composite_img = Image.fromarray(composite)
    mask_img = Image.fromarray(mask)
    
    composite_img.save('test_data/composite/sample_composite.jpg')
    mask_img.save('test_data/mask/sample_mask.png')
    
    print("Sample data created:")
    print("- Composite image: test_data/composite/sample_composite.jpg")
    print("- Mask image: test_data/mask/sample_mask.png")
    
    return 'test_data/composite/sample_composite.jpg', 'test_data/mask/sample_mask.png'

def test_single_image():
    """
    Test harmonization of a single image
    """
    print("\n=== Testing Single Image Harmonization ===")
    
    # Create sample data
    comp_path, mask_path = create_sample_data()
    
    # Initialize inferencer (without pre-trained model for now)
    print("Initializing DoveNet inferencer...")
    try:
        inferencer = CustomDoveNetInference(
            model_path='checkpoints/experiment_name_pretrain/latest_net_G.pth',
            device='cpu'
        )
        
        # Harmonize the image
        output_path = 'test_data/output/harmonized_sample.jpg'
        harmonized_img = inferencer.harmonize_image(comp_path, mask_path, output_path)
        
        print(f"✅ Harmonization completed! Output saved to: {output_path}")
        
    except Exception as e:
        print(f"❌ Error during harmonization: {str(e)}")
        print("\nNote: This error is expected if the pre-trained model is not available.")
        print("Please download the pre-trained model from the links in the README.md")

def test_batch_processing():
    """
    Test batch processing of multiple images
    """
    print("\n=== Testing Batch Processing ===")
    
    # Create multiple sample images
    os.makedirs('test_data/batch/composite', exist_ok=True)
    os.makedirs('test_data/batch/mask', exist_ok=True)
    
    for i in range(3):
        # Create different colored squares
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
        composite = np.zeros((256, 256, 3), dtype=np.uint8)
        composite[:, :] = [50, 50, 50]  # Dark background
        composite[80:120, 80:120] = colors[i]  # Colored square
        
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[80:120, 80:120] = 255
        
        composite_img = Image.fromarray(composite)
        mask_img = Image.fromarray(mask)
        
        composite_img.save(f'test_data/batch/composite/sample_{i+1}.jpg')
        mask_img.save(f'test_data/batch/mask/sample_{i+1}.png')
    
    print("Created 3 sample images for batch processing")
    
    try:
        inferencer = CustomDoveNetInference(
            model_path='checkpoints/experiment_name_pretrain/latest_net_G.pth',
            device='cpu'
        )
        
        # Process batch
        inferencer.harmonize_batch(
            composite_dir='test_data/batch/composite',
            mask_dir='test_data/batch/mask',
            output_dir='test_data/batch/output'
        )
        
        print("✅ Batch processing completed!")
        
    except Exception as e:
        print(f"❌ Error during batch processing: {str(e)}")
        print("\nNote: This error is expected if the pre-trained model is not available.")

def main():
    print("DoveNet Custom Inference Test")
    print("=" * 40)
    
    # Check if CUDA is available
    if torch.cuda.is_available():
        print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("ℹ️  CUDA not available, using CPU")
    
    # Test single image processing
    test_single_image()
    
    # Test batch processing
    test_batch_processing()
    
    print("\n" + "=" * 40)
    print("Test completed!")
    print("\nTo use with your own data:")
    print("1. Place your composite images in a folder")
    print("2. Place corresponding masks in another folder")
    print("3. Download the pre-trained model from the README links")
    print("4. Run: python DoveNet/custom_inference.py --composite your_image.jpg --mask your_mask.png --output result.jpg")

if __name__ == '__main__':
    main()
