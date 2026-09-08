#from utils import *
import subprocess
import os
from pathlib import Path

base_path = 'D:\\data\\'
experiment = 'lateral-septum'

model_path = Path(f"D:\\code\\clickbait-sleap\\clickbait-motivate-sparse-v2\\models\\n=1057")
output_dir = Path("D:\\onnx")


def run_sleap():
    sleap_command = 'sleap-nn export'
    # Ensure CUDA environment variables are set
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '0'  # or whatever GPU ID you want to use
    # Run sleap inference on each video

    
    cmd = f"conda run -n sleap-nn {sleap_command} {model_path} -o {output_dir} --format onnx"
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(f"Error: {result.stderr}")

run_sleap()
