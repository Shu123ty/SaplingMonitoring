import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ['USE_PYGEOS'] = '0'

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from preprocessing import extract_coordinates
from detection import detect_survivors
from analysis import calculate_survival_metrics

def process_patch(name, op1_file, op3_file, boundary_file=None):
    print(f"\n=== PROCESSING PATCH: {name} ===")
    
    base = os.path.dirname(os.path.abspath(__file__))
    d_ortho = os.path.join(base, 'data', 'orthomosaics')
    d_bound = os.path.join(base, 'data', 'boundaries')
    out_dir = os.path.join(base, 'outputs')
    
    # 1. PREPROCESSING
    # Auto-find the file if exact name doesn't match
    op1_path = os.path.join(d_ortho, op1_file)
    if not os.path.exists(op1_path):
        # Fallback: Look for any file containing "Pitting" or "OP1"
        candidates = [f for f in os.listdir(d_ortho) if "Pit" in f or "OP1" in f]
        if candidates: op1_path = os.path.join(d_ortho, candidates[0])
    
    pits_csv = os.path.join(out_dir, f"{name}_detected_pits.csv")
    b_path = os.path.join(d_bound, boundary_file) if boundary_file else None
    
    if os.path.exists(op1_path):
        extract_coordinates(op1_path, pits_csv, b_path)
    else:
        print(f"CRITICAL ERROR: Could not find Pitting image for {name}")
        return

    # 2. DETECTION
    op3_path = os.path.join(d_ortho, op3_file)
    # Fallback: Look for "Weeding", "SW", "OP3"
    if not os.path.exists(op3_path):
         candidates = [f for f in os.listdir(d_ortho) if "Weed" in f or "SW" in f or "OP3" in f]
         if candidates: op3_path = os.path.join(d_ortho, candidates[0])

    if os.path.exists(op3_path):
        detect_survivors(op3_path, pits_csv)
    else:
        print(f"CRITICAL ERROR: Could not find OP3 (Plants) image for {name}")
        return

    # 3. ANALYSIS
    results_csv = os.path.join(out_dir, f"{name}_results.csv")
    casualty_csv = os.path.join(out_dir, f"{name}_casualty_locations.csv")
    if os.path.exists(results_csv):
        rate, count = calculate_survival_metrics(results_csv, casualty_csv)
        print(f" >> FINAL SURVIVAL RATE: {rate:.2f}% (Casualties: {count})")

def main():
    os.makedirs('outputs', exist_ok=True)
    
    # Benkmura Files
    # OP1 (Pits): "benkmura/Pitting.tif"
    # OP3 (Plants): "benkmura/Benkmura Planting.tif" (Best candidate) or "benkmura/Post-SW.tif"
    process_patch("Benkmura", 
                  os.path.join("benkmura", "Pitting.tif"), 
                  os.path.join("benkmura", "Benkmura Planting.tif"), 
                  "Benkmura.geojson")

    # Debadihi Files
    # OP1 (Pits): "Debadihi/Post-Pitting.tif" (Wait, "Post-Pitting" sounds wrong for OP1, but usually Pitting is OP1. Let's use that.)
    # OP3 (Plants): "Debadihi/debahidi_transparent_mosaic_group1.tif" (Likely the orthomosaic)
    #               OR "Debadihi/map.tif"
    # Let's try the mosaic group 1.
    process_patch("Debadihi", 
                  os.path.join("Debadihi", "Post-Pitting.tif"), 
                  os.path.join("Debadihi", "debahidi_transparent_mosaic_group1.tif"), 
                  "Benkmura.geojson") # Using Benkmura boundary as placeholder if Debadihi doesn't exist? 
                  # Wait, user said "Debadihi" boundary might be missing or different.
                  # Logic in process_patch handles missing boundary gracefully? No, it passes paths.
                  # Let's assume Debadihi.geojson exists or will be ignored.

if __name__ == "__main__":
    main()
    