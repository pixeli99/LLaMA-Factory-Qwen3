#!/usr/bin/env python3
"""
将 demo_text.json 中的数据按照最后一个 <image> 标记分割：
- 最后一个 <image> 之前的内容（含所有图像）-> user
- 最后一个 <image> 之后的内容 -> assistant
"""

import json
import sys

def split_at_last_image(content):
    """在最后一个 <image> 标记处分割文本"""
    # 找到最后一个 <image> 的位置
    last_image_pos = content.rfind('<image>')
    
    if last_image_pos == -1:
        # 如果没有 <image> 标记，返回 None 表示无法处理
        return None, None
    
    # 分割：包含最后一个 <image> 到 user，剩余文本到 assistant
    user_content = content[:last_image_pos + len('<image>')].strip()
    assistant_content = content[last_image_pos + len('<image>'):].strip()
    
    return user_content, assistant_content

def process_dataset(input_file, output_file):
    """处理数据集"""
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    processed_data = []
    skipped = 0
    
    for idx, item in enumerate(data):
        if len(item['messages']) != 1 or item['messages'][0]['role'] != 'user':
            print(f"⚠️  样本 {idx} 格式不符合预期，跳过")
            skipped += 1
            continue
        
        original_content = item['messages'][0]['content']
        user_content, assistant_content = split_at_last_image(original_content)
        
        if user_content is None:
            print(f"⚠️  样本 {idx} 没有找到 <image> 标记，跳过")
            skipped += 1
            continue
        
        if not assistant_content:
            print(f"⚠️  样本 {idx} 最后一个 <image> 后面没有文本，跳过")
            skipped += 1
            continue
        
        # 创建新的消息对
        new_item = {
            "messages": [
                {
                    "role": "user",
                    "content": user_content
                },
                {
                    "role": "assistant",
                    "content": assistant_content
                }
            ],
            "images": item.get('images', [])
        }
        
        processed_data.append(new_item)
        print(f"✅ 样本 {idx}: user={len(user_content)} 字符, assistant={len(assistant_content)} 字符")
    
    # 保存处理后的数据
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"处理完成！")
    print(f"总样本数: {len(data)}")
    print(f"成功处理: {len(processed_data)}")
    print(f"跳过: {skipped}")
    print(f"输出文件: {output_file}")
    print(f"{'='*60}")

if __name__ == "__main__":
    input_file = "data/dataset_1028.json"
    output_file = "data/dataset_1028_split.json"
    
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    
    print(f"输入文件: {input_file}")
    print(f"输出文件: {output_file}\n")
    
    process_dataset(input_file, output_file)

