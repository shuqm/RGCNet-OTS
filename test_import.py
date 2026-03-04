#!/usr/bin/env python3
# 测试脚本 - 检查导入和基本设置

print("="*50)
print("开始测试导入...")
print("="*50)

try:
    print("1. 导入torch...")
    import torch
    print(f"   ✓ PyTorch版本: {torch.__version__}")
    print(f"   CUDA可用: {torch.cuda.is_available()}")
except Exception as e:
    print(f"   ✗ 错误: {e}")

try:
    print("2. 导入utils.utils...")
    from utils.utils import *
    print("   ✓ utils.utils导入成功")
except Exception as e:
    print(f"   ✗ 错误: {e}")

try:
    print("3. 导入CSS...")
    from methods.CSS import CSS
    print("   ✓ CSS导入成功")
except Exception as e:
    print(f"   ✗ 错误: {e}")

try:
    print("4. 导入pandas...")
    import pandas as pd
    print("   ✓ pandas导入成功")
except Exception as e:
    print(f"   ✗ 错误: {e}")

try:
    print("5. 导入openpyxl...")
    import openpyxl
    print("   ✓ openpyxl导入成功")
except Exception as e:
    print(f"   ✗ 错误: {e}")

try:
    print("6. 检查model_dict...")
    print(f"   可用模型: {list(model_dict.keys())}")
    print("   ✓ model_dict检查成功")
except Exception as e:
    print(f"   ✗ 错误: {e}")

try:
    print("7. 检查dataset配置...")
    datasets = ['cifar']
    dataset = datasets[0]
    print(f"   获取image_size...")
    image_size = get_image_size(model_name='ResNet18', dataset=dataset)
    print(f"   ✓ image_size: {image_size}")
except Exception as e:
    print(f"   ✗ 错误: {e}")

print("="*50)
print("测试完成！")
print("="*50)
