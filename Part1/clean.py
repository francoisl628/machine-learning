import os
import shutil

# Base directory (directory where the script is located)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Files and patterns to preserve (white list)
KEEP_FILES = [
    'ML_tek5_projet.pdf',
    'requirements.txt',
    'README.md',
    '.gitignore',
    os.path.basename(__file__) # The script itself
]

# File extensions to delete
DELETE_EXTENSIONS = {
    '.csv', '.npy', '.gz', '.ubyte', 
    '.pkl', '.pth', '.pt', 
    '.png', '.jpg', '.jpeg', 
    '.log', '.json', '.txt',
    '.pdf' # Will be checked against KEEP_FILES
}

# Directories to delete completely
DELETE_DIRS = [
    '__pycache__',
    '.ipynb_checkpoints'
    # 'data' # REMOVED: Do not delete data directory by default to prevent breaking notebooks
]

def clean_directory():
    print(f"Cleaning directory: {BASE_DIR}")
    
    # 1. Delete specific directories (and their contents)
    for dir_name in DELETE_DIRS:
        dir_path = os.path.join(BASE_DIR, dir_name)
        if os.path.exists(dir_path):
            try:
                shutil.rmtree(dir_path)
                print(f"Deleted directory: {dir_name}")
            except Exception as e:
                print(f"Error deleting directory {dir_name}: {e}")

    # 2. Delete files in the root directory based on extensions
    files = os.listdir(BASE_DIR)
    for file in files:
        file_path = os.path.join(BASE_DIR, file)
        
        # Skip directories here (handled above or ignored)
        if os.path.isdir(file_path):
            continue
            
        _, ext = os.path.splitext(file)
        
        if ext in DELETE_EXTENSIONS:
            if file in KEEP_FILES:
                continue
            
            try:
                os.remove(file_path)
                print(f"Deleted file: {file}")
            except Exception as e:
                print(f"Error deleting file {file}: {e}")

    # 3. Recursively clean __pycache__ and .ipynb_checkpoints in subdirectories
    for root, dirs, files in os.walk(BASE_DIR):
        # Modify dirs in-place to prune directories we don't want to walk into if necessary
        # But here we want to find cache dirs anywhere
        for dir_name in dirs:
            if dir_name in ['__pycache__', '.ipynb_checkpoints']:
                dir_path = os.path.join(root, dir_name)
                try:
                    shutil.rmtree(dir_path)
                    print(f"Deleted directory: {dir_path}")
                except Exception as e:
                    print(f"Error deleting directory {dir_path}: {e}")

if __name__ == "__main__":
    print("This script will delete generated files (data, models, plots, logs) in this directory.")
    confirm = input("Are you sure you want to proceed? (y/n): ")
    if confirm.lower() == 'y':
        clean_directory()
        print("Cleanup complete.")
    else:
        print("Cleanup cancelled.")
