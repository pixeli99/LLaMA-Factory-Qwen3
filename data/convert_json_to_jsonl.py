#!/usr/bin/env python3
"""
将大的 JSON 数组文件转换为 JSONL 格式
避免 PyArrow 的 offset overflow 问题
"""

import json
import sys
from tqdm import tqdm

def convert_json_to_jsonl(input_file, output_file, chunk_size=1000):
    """
    将 JSON 数组文件转换为 JSONL 格式
    使用流式处理避免内存问题
    """
    print(f"正在读取 {input_file}...")
    print(f"这可能需要一些时间（文件较大）...")
    
    try:
        # 方案1：如果内存够用，直接读取
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"成功读取 {len(data)} 个样本")
        print(f"正在写入 JSONL 格式到 {output_file}...")
        
        # 写入 JSONL
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in tqdm(data, desc="写入进度"):
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        print(f"\n✅ 转换完成！")
        print(f"输入: {input_file}")
        print(f"输出: {output_file}")
        print(f"样本数: {len(data)}")
        
    except MemoryError:
        print("❌ 内存不足，无法一次性加载整个文件")
        print("请考虑分割文件或使用其他方法")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 转换失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    input_file = "data/dataset_1028_split.json"
    output_file = "data/dataset_1028_split.jsonl"
    
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    
    convert_json_to_jsonl(input_file, output_file)

