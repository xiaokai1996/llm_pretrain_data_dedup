import sys
import pandas as pd
import glob
import os

def parquet_to_csv(parquet_dir, output_csv):
    # Find all parquet files in the directory
    files = glob.glob(os.path.join(parquet_dir, "*.parquet"))
    
    if not files:
        print(f"No parquet files found in {parquet_dir}")
        return

    print(f"Found {len(files)} parquet parts. Merging...")
    
    # Read and concatenate
    dfs = [pd.read_parquet(f) for f in files]
    full_df = pd.concat(dfs, ignore_index=True)
    
    # Save to CSV
    full_df.to_csv(output_csv, index=False)
    print(f"Saved {len(full_df)} rows to {output_csv}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 parquet_viewer.py <parquet_directory> [output.csv]")
        sys.exit(1)
        
    input_dir = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else input_dir.rstrip('/') + ".csv"
    
    parquet_to_csv(input_dir, output_file)
