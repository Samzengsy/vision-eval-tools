# -*- coding: utf-8 -*-
import os
import os.path as osp
import shutil
from tqdm import tqdm

def merge_datasets(source_dirs, target_dir):
    """合并多个源目录的数据到目标目录"""
    os.makedirs(target_dir, exist_ok=True)
    
    print(f"开始合并数据到: {target_dir}")
    for src_dir in source_dirs:
        print(f"处理源目录: {src_dir}")
        if not osp.exists(src_dir):
            print(f"警告: 目录不存在 {src_dir}")
            continue
            
        for root, _, files in os.walk(src_dir):
            for file in tqdm(files, desc=f"正在复制 {osp.basename(root)}"):
                src_path = osp.join(root, file)
                rel_path = osp.relpath(src_path, src_dir)
                dst_path = osp.join(target_dir, rel_path)
                
                os.makedirs(osp.dirname(dst_path), exist_ok=True)
                
                if osp.exists(dst_path):
                    # 如果文件已存在，添加批次前缀
                    filename, ext = osp.splitext(file)
                    new_filename = f"{osp.basename(root)}_{filename}{ext}"
                    dst_path = osp.join(osp.dirname(dst_path), new_filename)
                
                shutil.copy2(src_path, dst_path)
    
    print("数据合并完成")

if __name__ == '__main__':
    # 源数据目录
    source_dirs = [
        '/dir1/',
        '/dir2/',
        '/dir3/'
    ]
    
    # 目标目录
    target_dir = '/target_dir'
    
    merge_datasets(source_dirs, target_dir)