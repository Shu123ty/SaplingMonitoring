import rasterio
from rasterio.features import shapes
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import shape, Point
import os
import cv2  # Added for morphology
from concurrent.futures import ProcessPoolExecutor, as_completed

def process_window(tif_path, window, threshold):
    """
    Process a single window of the TIF. 
    Returns a list of dicts {'lat': y, 'lon': x} for found pits.
    """
    local_points = []
    try:
        with rasterio.open(tif_path) as src:
            # Read just this window
            image_block = src.read(1, window=window)
            
            # Skip empty/silent blocks to save CPU
            if image_block.max() == 0:
                return []
                
            # Create mask
            # Note: image_block is usually (1, H, W) or (H, W). rasterio read(1) returns (H,W).
            # Wait, src.read(1, window=...) returns 2D array (H,W).
            
            mask = (image_block > 0) & (image_block < threshold)
            
            if not mask.any():
                return []

            # SPEED OPTIMIZATION: Remove noise BEFORE vectorization
            # Convert boolean mask to uint8 for OpenCV
            mask_u8 = mask.astype('uint8')
            
            # Kernel for opening (removes small specks)
            kernel = np.ones((3,3), np.uint8)
            cleaned_mask = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
            
            if not cleaned_mask.any():
                return []

            # Adjust transform for this window
            window_transform = src.window_transform(window)
            
            # Pass cleaned mask to shapes
            results = shapes(image_block, mask=cleaned_mask, transform=window_transform)
            
            count = 0
            for geom, val in results:
                count += 1
                geom_shape = shape(geom)
                # Reduced area filter for debugging
                if geom_shape.area > 0.0:
                    centroid = geom_shape.centroid
                    local_points.append({'lat': centroid.y, 'lon': centroid.x})
                    
            if len(local_points) > 0:
                 pass 
                 
    except Exception as e:
        print(f"DEBUG: Window error: {e}")
        return []
        
    return local_points

def extract_coordinates(tif_path, output_csv, boundary_path=None):
    print(f"   [Preprocessing] Opening {os.path.basename(tif_path)}...")
    
    # Prepare lists for batch processing
    all_points = []
    
    with rasterio.open(tif_path) as src:
        transform = src.transform
        profile = src.profile
        height = src.height
        width = src.width
        
        # 1. Calculate Threshold safely (using a center crop)
        # Reading a downsampled overview caused skew (threshold 109 vs 150). 
        # We now read a high-res center crop.
        cy, cx = src.height // 2, src.width // 2
        # Ensure window is within bounds and reasonable size
        chk = 2048
        # Crop to image dims
        w_top = max(0, cy - chk//2)
        w_left = max(0, cx - chk//2)
        w_h = min(chk, src.height - w_top)
        w_w = min(chk, src.width - w_left)
        
        t_window = rasterio.windows.Window(w_left, w_top, w_w, w_h)
        overview = src.read(1, window=t_window)
        
        valid_pixels = overview[overview > 0]
        if valid_pixels.size > 0:
            p5 = np.percentile(valid_pixels, 5)
            p15 = np.percentile(valid_pixels, 15)
            mean_val = np.mean(valid_pixels)
            print(f"     > Stats (Center Crop): Mean={mean_val:.1f}, 5%={p5}, 15%={p15}")
            threshold = float(p15)
        else:
            print("     > Warn: Center crop empty. Fallback to 50.")
            threshold = 50.0
            
        if threshold < 10: threshold = 50.0
        # Check for 16-bit scaling awareness (if max > 255 but threshold < 100, might be mismatch, but percentile usually handles it)
        
        print(f"     > Calculated Threshold: {threshold:.2f} (from center crop)")

        # 2. Generate Windows
        chunk_size = 2048 # Good balance for multiprocessing
        windows = []
        for row_off in range(0, height, chunk_size):
            for col_off in range(0, width, chunk_size):
                window = rasterio.windows.Window(col_off, row_off, chunk_size, chunk_size)
                window = window.intersection(rasterio.windows.Window(0, 0, width, height))
                windows.append(window)
                
    # 3. Multiprocessing
    # Use aggressively high worker count for max speed, constrained by CPU
    # Use safe worker count to prevent OOM
    max_workers = min(os.cpu_count() or 4, 4)
    print(f"     > Starting Multiprocessing with {max_workers} workers on {len(windows)} blocks...")
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_window, tif_path, w, threshold): i for i, w in enumerate(windows)}
        
        completed = 0
        total = len(windows)
        
        for future in as_completed(futures):
            completed += 1
            if completed % 10 == 0:
                print(f"     > Progress: {completed}/{total} blocks ({(completed/total)*100:.1f}%)", end='\r')
            
            try:
                res = future.result()
                if res:
                    all_points.extend(res)
                    # Debug log occasionally
                    if len(all_points) > 0 and len(all_points) % 1000 < 100:
                         pass # print(f"     > Total points so far: {len(all_points)}")
            except Exception as e:
                print(f"     > Block Error: {e}")
                
    print(f"\n     > Raw pits detected: {len(all_points)}")

    df = pd.DataFrame(all_points)
    
    if df.empty:
        print("   [WARN] No pits detected! Check thresholds.")
        df = pd.DataFrame(columns=['lat', 'lon'])
    
    if boundary_path and os.path.exists(boundary_path) and not df.empty:
        print(f"   [Preprocessing] Filtering with boundary...")
        try:
            gdf_boundary = gpd.read_file(boundary_path)
            
            gdf_points = gpd.GeoDataFrame(
                df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=src.crs
            )
            
            if gdf_boundary.crs != src.crs:
                gdf_boundary = gdf_boundary.to_crs(src.crs)
            
            # spatial join
            gdf_filtered = gpd.sjoin(gdf_points, gdf_boundary, predicate='within')
            
            if gdf_filtered.empty:
                print("     > [WARN] All points removed by boundary! Ignoring boundary filter to proceed.")
                # df = pd.DataFrame(columns=['lat', 'lon']) # DISABLED to allow processing
            else:
                df = pd.DataFrame({'lat': gdf_filtered.geometry.y, 'lon': gdf_filtered.geometry.x})
                print(f"     > Points kept after boundary: {len(df)}")
                
        except Exception as e:
            print(f"     > Boundary Warning: {e}")

    df.to_csv(output_csv, index=False)
    print(f"   [Preprocessing] Saved {len(df)} pits to {os.path.basename(output_csv)}")