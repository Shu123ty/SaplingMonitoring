
import rasterio
import pandas as pd
import numpy as np
import cv2
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

def process_chunk(chunk_df, tif_path, buffer_size=25):
    """
    Process a chunk of points in a separate process.
    Opens the TIF independently to avoid race conditions.
    """
    results = []
    local_debug_images = []
    
    try:
        with rasterio.open(tif_path) as src:
            # Check bit depth once per chunk
            profile = src.profile
            is_16bit = profile['dtype'] == 'uint16'
            
            for index, row in chunk_df.iterrows():
                try:
                    py, px = src.index(row['lon'], row['lat'])
                    
                    window = rasterio.windows.Window(
                        px - buffer_size, py - buffer_size, 
                        buffer_size * 2, buffer_size * 2
                    )
                    
                    # Read window securely
                    w_data = src.read(window=window, boundless=True, fill_value=0)
                    
                    if w_data.shape[0] >= 3:
                        # CHW -> HWC
                        img_crop = w_data[:3, :, :].transpose(1, 2, 0)
                        
                        if is_16bit or img_crop.max() > 255:
                            img_crop = cv2.normalize(img_crop, None, 0, 255, cv2.NORM_MINMAX)
                        
                        img_crop = img_crop.astype('uint8')
                        
                        # HSV Detection
                        hsv = cv2.cvtColor(img_crop, cv2.COLOR_RGB2HSV)
                        lower_green = np.array([20, 20, 20])
                        upper_green = np.array([90, 255, 255])
                        
                        mask = cv2.inRange(hsv, lower_green, upper_green)
                        green_pixels = cv2.countNonZero(mask)
                        
                        # Threshold: >2.5% green pixels (approx 60 pixels in 50x50 window)
                        # buffer 25 -> 50x50 = 2500 pixels. 5% = 125. 
                        # Relaxed to 20 pixels to catch very small saplings
                        status = "Survived" if green_pixels > 20 else "Casualty"
                        
                        # Save a few debug images
                        if len(local_debug_images) < 2:
                             # Draw status
                            color = (0, 255, 0) if status == "Survived" else (0, 0, 255)
                            cv2.rectangle(img_crop, (0,0), (buffer_size*2-1, buffer_size*2-1), color, 1)
                            local_debug_images.append(img_crop)
                    else:
                        status = "Casualty"
                except Exception:
                    status = "Casualty"
                
                results.append((index, status))
    except Exception as e:
        print(f"Error in worker: {e}")
        # fill remaining with error
        for index, _ in chunk_df.iterrows():
            results.append((index, "Error"))

    return results, local_debug_images

def detect_survivors(tif_path, coordinates_csv, buffer_size=25):
    print(f"   [Detection] Scanning {os.path.basename(tif_path)} with MULTIPROCESSING...")
    df = pd.read_csv(coordinates_csv)
    
    if df.empty:
        print("   [WARN] Empty CSV. Skipping.")
        df['status'] = []
        out = coordinates_csv.replace("detected_pits.csv", "results.csv")
        df.to_csv(out, index=False)
        return

    # Determine chunk size and workers
    # Limit to max 4 workers, or half the CPUs, to prevent system freeze
    cpu_limit = max(1, (os.cpu_count() or 2) // 2)
    num_workers = min(cpu_limit, 4)
    
    # Don't use too many workers if few points
    if len(df) < 100: num_workers = 1
    
    chunk_size = int(np.ceil(len(df) / num_workers))
    chunks = [df.iloc[i:i + chunk_size] for i in range(0, len(df), chunk_size)]
    
    print(f"     > Starting {num_workers} workers for {len(df)} points...")
    
    final_results = {}
    all_debug_images = []
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_chunk, chunk, tif_path, buffer_size): i for i, chunk in enumerate(chunks)}
        
        for future in as_completed(futures):
            try:
                chunk_res, debug_imgs = future.result()
                for idx, status in chunk_res:
                    final_results[idx] = status
                all_debug_images.extend(debug_imgs)
            except Exception as e:
                print(f"     > Worker failed: {e}")

    # Reassemble results in order
    df['status'] = [final_results.get(i, "Error") for i in df.index]
    
    # Save Output
    out_path = coordinates_csv.replace("detected_pits.csv", "results.csv")
    df.to_csv(out_path, index=False)
    
    # Save Debug Montage
    if all_debug_images:
        try:
            # Take just first 10
            montage_imgs = all_debug_images[:10]
            montage = np.hstack(montage_imgs)
            out_img = os.path.join(os.path.dirname(coordinates_csv), 'debug_view.jpg')
            cv2.imwrite(out_img, cv2.cvtColor(montage, cv2.COLOR_RGB2BGR))
            print("     > Debug image saved.")
        except:
            pass
            
    print(f"   [Detection] Saved to {out_path}")

if __name__ == "__main__":
    # Test stub
    pass