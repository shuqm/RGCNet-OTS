#!/usr/bin/env python3
"""
测试 GCN 集成到 CSS 模型的脚本
"""

import torch
import sys
sys.path.insert(0, '.')

from utils.utils import model_dict
from methods.CSS import CSS

def test_gcn_integration():
    """测试 GCN 是否正确集成到 CSS 模型"""
    print("=" * 60)
    print("测试 GCN 集成到 CSS 模型")
    print("=" * 60)
    
    # 测试参数
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        print("✓ GPU 可用")
    else:
        print("✗ GPU 不可用，使用 CPU")
    
    try:
        # 创建模型（启用 GCN）
        print("\n1. 创建 CSS 模型（启用 GCN）...")
        model = CSS(
            model_func=model_dict['ResNet18'],
            n_way=4,
            n_support=5,
            use_cuda=use_cuda,
            adaptation=False,
            image_size=(64, 64),
            classification_head='consine',
            use_gcn=True,
            gcn_hidden_dim=512,
            gcn_k=5
        )
        print("✓ 模型创建成功")
        
        # 将模型移到 GPU（如果可用）
        if use_cuda:
            print("\n2. 将模型移到 GPU...")
            model = model.cuda()
            print("✓ 模型已移到 GPU")
        
        # 测试前向传播
        print("\n3. 测试前向传播...")
        
        # 创建虚拟输入（4 个类，每类 5 个支撑样本 + 3 个查询样本）
        batch_size = 4 * (5 + 3)  # 4个类, 5个支撑, 3个查询
        x = torch.randn(4, 8, 3, 64, 64)  # (n_way, n_support + n_query, 3, 64, 64)
        if use_cuda:
            x = x.cuda()
        
        model.n_way = 4
        model.n_support = 5
        model.n_query = 3
        
        # 测试 parse_feature
        print("   - 测试特征提取...")
        z_support, z_query = model.parse_feature(x)
        print(f"     Support 特征形状: {z_support.shape}")
        print(f"     Query 特征形状: {z_query.shape}")
        
        # 测试 GCN 应用
        print("   - 测试 GCN 应用...")
        n_batch = z_support.shape[0]
        n_support = z_support.shape[1]
        n_query = z_query.shape[1]
        z_merged = torch.cat([z_support, z_query], dim=1)
        z_merged_flat = z_merged.reshape(n_batch * (n_support + n_query), -1)
        
        print(f"     输入到 GCN 的形状: {z_merged_flat.shape}")
        z_gcn = model.apply_gcn(z_merged_flat)
        print(f"     GCN 输出形状: {z_gcn.shape}")
        
        # 测试完整前向传播
        print("   - 测试完整前向传播...")
        scores = model.set_pre_train_forward(x)
        print(f"     预测分数形状: {scores.shape}")
        
        print("\n✓ 所有测试通过！")
        print("\nGCN 集成成功！")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n✗ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = test_gcn_integration()
    sys.exit(0 if success else 1)
