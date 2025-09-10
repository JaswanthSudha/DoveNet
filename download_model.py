#!/usr/bin/env python3
"""
Script to download the pre-trained DoveNet model
"""

import os
import requests
import sys
from pathlib import Path

def download_file(url, filename):
    """
    Download a file from URL with progress bar
    """
    print(f"Downloading {filename}...")
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\rProgress: {percent:.1f}%", end='', flush=True)
        
        print(f"\n✅ Downloaded {filename}")
        return True
        
    except Exception as e:
        print(f"\n❌ Error downloading {filename}: {str(e)}")
        return False

def main():
    print("DoveNet Pre-trained Model Downloader")
    print("=" * 40)
    
    # Create checkpoints directory
    checkpoint_dir = Path("checkpoints/experiment_name_pretrain")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Model URLs (from README.md)
    model_urls = {
        "latest_net_G.pth": "https://www.dropbox.com/scl/fi/oxk3w2dm4enmlgdl693aq/latest_net_G.pth?rlkey=uld33ykiadzgocmdz53oom9mg&st=mof0ccv5&dl=1"
    }
    
    print("Available pre-trained models:")
    print("1. DoveNet (Batch Normalization) - latest_net_G.pth")
    print("\nNote: The model is approximately 200MB")
    
    # Download the model
    model_file = checkpoint_dir / "latest_net_G.pth"
    
    if model_file.exists():
        print(f"✅ Model already exists at {model_file}")
        response = input("Do you want to re-download? (y/n): ").lower()
        if response != 'y':
            print("Skipping download.")
            return
    
    print(f"\nDownloading model to {model_file}...")
    
    success = download_file(model_urls["latest_net_G.pth"], str(model_file))
    
    if success:
        print(f"\n🎉 Model downloaded successfully!")
        print(f"Location: {model_file}")
        print("\nYou can now run inference with your own data using:")
        print("python DoveNet/custom_inference.py --composite your_image.jpg --mask your_mask.png --output result.jpg")
    else:
        print("\n❌ Failed to download model.")
        print("\nAlternative download methods:")
        print("1. Manual download from: https://www.dropbox.com/scl/fi/oxk3w2dm4enmlgdl693aq/latest_net_G.pth?rlkey=uld33ykiadzgocmdz53oom9mg&st=mof0ccv5&dl=1")
        print("2. Or from Baidu Cloud (access code: 8q8a): https://pan.baidu.com/s/12oGrBF88O-x0BlWGVkMjag")
        print("3. Save the downloaded file as: checkpoints/experiment_name_pretrain/latest_net_G.pth")

if __name__ == '__main__':
    main()
