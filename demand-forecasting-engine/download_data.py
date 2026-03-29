import kagglehub
import shutil
import os
import glob

# 1. Download latest version
print("Downloading dataset...")
path = kagglehub.dataset_download("atomicd/retail-store-inventory-and-demand-forecasting")
print("Path to dataset files:", path)

# 2. Find the target CSV file (expecting something around 6MB / and looks like retail data)
csv_files = glob.glob(os.path.join(path, "*.csv"))
print(f"Found CSV files: {csv_files}")

if not csv_files:
    print("No CSV files found in the dataset.")
    exit(1)

# Sort by size to find the "real" data (around 6MB expected)
csv_files.sort(key=lambda x: os.path.getsize(x), reverse=True)
target_file = csv_files[0]
print(f"Targeting largest file: {target_file} ({os.path.getsize(target_file)} bytes)")

# 3. Destination
dest_dir = "data"
os.makedirs(dest_dir, exist_ok=True)
dest_path = os.path.join(dest_dir, "real_sales.csv")

# 4. Copy
shutil.copy(target_file, dest_path)
print(f"Successfully copied to {dest_path}")
