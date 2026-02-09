'''Some other util functions'''
import os
import time
import torch
from typing import List 
import json

def check_path(path: str, expected_type: str, name: str = ""):
    """
    Check whether a path exists and matches required type.
    expected_type: "file" or "dir"
    name: optional string for error message (e.g., 'metadata_file')
    """
    if expected_type == "file":
        if not os.path.isfile(path):
            raise ValueError(f"{name or path} must be an existing FILE, but not found at: {path}")
    elif expected_type == "dir":
        if not os.path.isdir(path):
            raise ValueError(f"{name or path} must be an existing DIRECTORY, but not found at: {path}")
    elif expected_type == "parent_dir":
        if not os.path.isdir(os.path.dirname(path)):
            raise ValueError( f"The parent directory for {name or path} must exist, but directory not found: {path}")
    else:
        raise ValueError(f"expected_type must be 'file' or 'dir' or 'parent_dir', got {expected_type}")
    
def log(msg: str, level: str = "INFO") -> None:
    """Unified, grep-friendly logging."""
    print(f"[{level}] {msg}")

def banner(title: str) -> None:
    """Pretty section header to visually separate phases."""
    bar = "-" * 10
    print(f"{bar} {title} {bar}")

def print_dict(d: dict, indent: int = 0, title: str = None) -> None:
    """
    Nicely print the contents of a dictionary (supports nested dicts).
    Args:
        d (dict): The dictionary to print.
        indent (int): Current indentation level (for recursion).
        title (str): Optional title printed before the dict.
    """
    prefix = " " * indent
    if title:
        print(f"[INFO] {title}")
        # print(f"{'-' * (len(title) + 8)}")
    if not isinstance(d, dict):
        print(f"{prefix}(Not a dict) -> {d}")
        return
    for key, value in d.items():
        if isinstance(value, dict):
            print(f"{prefix}{key}:")
            print_dict(value, indent + 4)  # recursive call for nested dicts
        else:
            val_type = type(value).__name__
            print(f"{prefix}{key:<30} = {value}   ({val_type})")
    # if title:
    #     print(f"{'-' * (len(title) + 8)}\n")

def print_running_time(start_time: float, label: str = "Elapsed") -> None:
    """Print running time since start_time (time.time())."""
    dt = time.time() - start_time
    print(f"{label}: {dt:.2f}s")

def create_clean_dict(d):
    """Remove keys with None or empty-string values"""
    return {k: v for k, v in d.items() if v not in [None, ""]}

def check_gpu():
    if torch.cuda.is_available():
        print("\n🔹 GPU usage info:")
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info()
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"🔵 Total GPU memory: {total / 1024**3:.2f} GB")
        print(f"🟣 Used GPU memory:  {(total - free) / 1024**3:.2f} GB")
        print(f"     Allocated: {torch.cuda.memory_allocated(i)/1024**3:.2f} GB")
        print(f"     Reserved:  {torch.cuda.memory_reserved(i)/1024**3:.2f} GB")
        print(f"🟢 Free GPU memory:  {free / 1024**3:.2f} GB\n")

def chunk_list(lst: List, chunk_size: int):
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]
        
def write_jsonl(path: str, records: List[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            
def stable_seed(*parts: str) -> int:
    return sum(ord(c) for c in "|".join(parts)) % 2_147_483_647