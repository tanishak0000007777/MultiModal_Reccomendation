import os
import requests
from tqdm import tqdm


def download_images(df, save_dir="data/raw/images", max_images=15000):
    """
    Download product images from URLs
    Increased to 15K to ensure 10K+ valid samples after filtering
    """
    os.makedirs(save_dir, exist_ok=True)
    
    count = 0
    
    for i, row in tqdm(df.iterrows(), total=min(len(df), max_images)):
        
        if count >= max_images:
            break
        
        file_path = os.path.join(save_dir, f"{i}.jpg")
        
        # Skip if exists
        if os.path.exists(file_path):
            count += 1
            continue
        
        url = row.get("imgUrl")
        
        if not isinstance(url, str) or url.strip() == "":
            continue
        
        try:
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200 and "image" in response.headers.get("Content-Type", ""):
                with open(file_path, "wb") as f:
                    f.write(response.content)
                count += 1
        except:
            continue
    
    print(f"✓ Total images: {count}")