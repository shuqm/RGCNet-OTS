import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolution(nn.Module):
    """单层图卷积"""
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        """权重初始化"""
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        """
        Args:
            x: 特征矩阵 (N, in_features)
            adj: 邻接矩阵 (N, N)
        Returns:
            输出 (N, out_features)
        """
        support = torch.mm(x, self.weight)  # (N, out_features)
        output = torch.mm(adj, support)  # (N, out_features)
        
        if self.bias is not None:
            output = output + self.bias
        return output


class GCN(nn.Module):
    """图卷积神经网络"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.5):
        """
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐层维度
            output_dim: 输出维度
            num_layers: GCN 层数
            dropout: dropout 比例
        """
        super(GCN, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.dropout = dropout

        # 构建 GCN 层
        self.layers = nn.ModuleList()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        
        for i in range(num_layers):
            self.layers.append(GraphConvolution(dims[i], dims[i + 1]))

    def forward(self, x, adj):
        """
        Args:
            x: 特征矩阵 (N, input_dim)
            adj: 邻接矩阵 (N, N)
        Returns:
            输出 (N, output_dim)
        """
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            if i < self.num_layers - 1:  # 非输出层应用激活函数和dropout
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class KNearestNeighborGraph:
    """基于 K-最近邻构建图"""
    def __init__(self, k=5, distance_metric='cosine'):
        """
        Args:
            k: 近邻数量
            distance_metric: 距离度量 ('cosine' 或 'euclidean')
        """
        self.k = k
        self.distance_metric = distance_metric

    def build_adjacency_matrix(self, features, normalize=True):
        """
        构建邻接矩阵
        Args:
            features: 特征矩阵 (N, D)
            normalize: 是否进行归一化
        Returns:
            邻接矩阵 (N, N)
        """
        n = features.size(0)
        device = features.device
        
        # 计算距离矩阵
        if self.distance_metric == 'cosine':
            # 余弦距离
            features_normalized = F.normalize(features, p=2, dim=1)
            distances = 1 - torch.mm(features_normalized, features_normalized.t())
        else:  # euclidean
            # 欧氏距离
            distances = torch.cdist(features, features, p=2)
        
        # 设置对角线为无穷大（避免自连接）
        distances.fill_diagonal_(float('inf'))
        
        # 获取 K 个最近邻
        k = min(self.k, n - 1)  # 确保 k 不超过总样本数-1
        _, indices = torch.topk(distances, k, dim=1, largest=False)  # (N, k)
        
        # 构建邻接矩阵
        adj = torch.zeros((n, n), device=device)
        
        for i in range(n):
            for j in indices[i]:
                adj[i, j] = 1.0
                adj[j, i] = 1.0  # 无向图
        
        if normalize:
            # 度数归一化：D^(-1/2) * A * D^(-1/2)
            degree = adj.sum(dim=1, keepdim=True)
            degree = torch.clamp(degree, min=1e-6)  # 避免除以零
            degree_inv_sqrt = torch.pow(degree, -0.5)
            adj_normalized = degree_inv_sqrt * adj * degree_inv_sqrt
            return adj_normalized
        
        return adj


class GCNWithKNN(nn.Module):
    """整合 K-近邻图构建的 GCN"""
    def __init__(self, input_dim, hidden_dim, output_dim, k=5, num_layers=2, dropout=0.5):
        """
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐层维度
            output_dim: 输出维度
            k: K-近邻中的 k 值
            num_layers: GCN 层数
            dropout: dropout 比例
        """
        super(GCNWithKNN, self).__init__()
        self.gcn = GCN(input_dim, hidden_dim, output_dim, num_layers=num_layers, dropout=dropout)
        self.knn_builder = KNearestNeighborGraph(k=k, distance_metric='cosine')

    def forward(self, x):
        """
        Args:
            x: 特征矩阵 (N, input_dim)
        Returns:
            GCN 处理后的输出 (N, output_dim)
        """
        # 构建 K-近邻图
        adj = self.knn_builder.build_adjacency_matrix(x, normalize=True)
        # 通过 GCN
        output = self.gcn(x, adj)
        return output
