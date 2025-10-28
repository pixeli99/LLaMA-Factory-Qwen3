#!/usr/bin/env python3
"""
智能转义 HTML 标签：
- 根据样本的 images/videos/audios 字段判断哪些是真正的多模态 token
- 其他的都转义
"""

import json
from tqdm import tqdm

def fix_sample(item):
    """修复单个样本"""
    has_images = bool(item.get('images'))
    has_videos = bool(item.get('videos'))
    has_audios = bool(item.get('audios'))
    
    for message in item.get('messages', []):
        content = message.get('content', '')
        
        # 如果没有对应的媒体字段，就转义这些标签
        if not has_videos and '<video>' in content:
            content = content.replace('<video>', '&lt;video&gt;')
        
        if not has_audios and '<audio>' in content:
            content = content.replace('<audio>', '&lt;audio&gt;')
        
        # 转义其他常见的 HTML 标签
        html_tags = ['canvas', 'div', 'span', 'p', 'a', 'img', 'br', 'hr', 
                     'table', 'tr', 'td', 'th', 'ul', 'ol', 'li', 'h1', 'h2', 
                     'h3', 'h4', 'h5', 'h6', 'form', 'input', 'button', 'label',
                     'select', 'option', 'textarea', 'iframe', 'script', 'style']
        
        for tag in html_tags:
            content = content.replace(f'<{tag}>', f'&lt;{tag}&gt;')
            content = content.replace(f'</{tag}>', f'&lt;/{tag}&gt;')
        
        message['content'] = content
    
    return item

def process_jsonl(input_file, output_file):
    """处理 JSONL 文件"""
    print(f"正在处理 {input_file}...")
    
    fixed_count = 0
    total_count = 0
    
    with open(input_file, 'r', encoding='utf-8') as fin, \
         open(output_file, 'w', encoding='utf-8') as fout:
        
        for line in tqdm(fin, desc="处理进度"):
            total_count += 1
            try:
                item = json.loads(line.strip())
                original_str = json.dumps(item, ensure_ascii=False)
                
                # 修复样本
                item = fix_sample(item)
                fixed_str = json.dumps(item, ensure_ascii=False)
                
                if original_str != fixed_str:
                    fixed_count += 1
                
                # 写入
                fout.write(fixed_str + '\n')
                
            except Exception as e:
                print(f"\n❌ 处理行 {total_count} 时出错: {e}")
                continue
    
    print(f"\n{'='*60}")
    print(f"✅ 处理完成！")
    print(f"总样本数: {total_count}")
    print(f"修改样本数: {fixed_count}")
    print(f"输出文件: {output_file}")
    print(f"{'='*60}")

if __name__ == "__main__":
    input_file = "data/dataset_1028_split.jsonl"
    output_file = "data/dataset_1028_split_fixed.jsonl"
    
    process_jsonl(input_file, output_file)

