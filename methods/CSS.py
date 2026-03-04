import torch
from torch import nn
import numpy as np
import copy
from methods.meta_template import MetaTemplate
from methods import optimal_transport
from methods.gcn import GCNWithKNN
from torchvision import transforms
from PIL import Image
import pandas as pd
from optimal_transport.optimal_transport import OptimalTransport
from methods.confusionmatrix import ConfusionMatrix


class CSS(MetaTemplate):
    def __init__(self, model_func, n_way, n_support, use_cuda=True, adaptation=False, image_size=(84, 84),
                 classification_head='cosine', use_gcn=True, gcn_hidden_dim=512, gcn_k=5):
        super(CSS, self).__init__(model_func, n_way, n_support, use_cuda=use_cuda, adaptation=adaptation)
        self.loss_fn = nn.CrossEntropyLoss()
        self.pre_feature_extractor = copy.deepcopy(self.feature_extractor)
        self.ssl_feature_extractor = copy.deepcopy(self.feature_extractor)
        
        # GCN 模块
        self.use_gcn = use_gcn
        if self.use_gcn:
            self.gcn = GCNWithKNN(
                input_dim=self.feature_extractor.final_feat_dim,
                hidden_dim=gcn_hidden_dim,
                output_dim=self.feature_extractor.final_feat_dim,
                k=gcn_k,
                num_layers=2,
                dropout=0.5
            )
        
        self.projection_mlp_1 = nn.Sequential(
            nn.Linear(self.feature_extractor.final_feat_dim, 2048),
        )
        self.projection_mlp_2 = nn.Sequential(
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            nn.Linear(2048, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            nn.Linear(2048, 2048),
            nn.BatchNorm1d(2048)
        )
        self.prediction_mlp = nn.Sequential(
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 2048),
        )
        self.alpha = nn.Parameter(torch.ones([1]))
        self.gamma = nn.Parameter(torch.ones([1]) * 2, requires_grad=False)
        self.image_size = image_size
        self.classification_head = classification_head

    def cosine_similarity(self, x, y):
        # x: m x d
        # y: n x d
        # return: m x n
        assert x.size(1) == y.size(1)
        x = torch.nn.functional.normalize(x, dim=1)
        y = torch.nn.functional.normalize(y, dim=1)
        x = x.unsqueeze(1).expand(x.size(0), y.size(0), x.size(1))  # [m,1*n,d]
        y = y.unsqueeze(0).expand(x.shape)  # [1*m,n,d]
        return (x * y).sum(2)

    def apply_gcn(self, features):
        """应用 GCN 到特征"""
        if self.use_gcn:
            features = self.gcn(features)
        return features

    def euclidean_dist(self, x, y):
        # x: m x d
        # y: n x d
        # return: m x n
        assert x.size(1) == y.size(1)
        x = x.unsqueeze(1).expand(x.size(0), y.size(0), x.size(1))  # [m,1*n,d]
        y = y.unsqueeze(0).expand(x.shape)  # [1*m,n,d]
        return torch.pow(x - y, 2).sum(2)

    def set_pre_train_forward(self, x):
        z_support, z_query = self.parse_feature(x)
        
        # 应用 GCN (在 projection 之前)
        # 将 support 和 query 合并后应用 GCN
        if self.use_gcn:
            n_batch = z_support.shape[0]
            n_support = z_support.shape[1]
            n_query = z_query.shape[1]
            # 合并: [N, S+Q, d]
            z_merged = torch.cat([z_support, z_query], dim=1)  # [N, S+Q, d]
            # 展平为 [N*(S+Q), d] 以应用 GCN
            z_merged_flat = z_merged.reshape(n_batch * (n_support + n_query), -1)  # [N*(S+Q), d]
            z_merged_flat = self.apply_gcn(z_merged_flat)  # [N*(S+Q), d]
            # 恢复形状: [N, S+Q, d]
            z_merged = z_merged_flat.reshape(n_batch, n_support + n_query, -1)
            z_support = z_merged[:, :n_support]
            z_query = z_merged[:, n_support:]
        
        z_support = self.projection_mlp_1(z_support)
        z_query = self.projection_mlp_1(z_query)
        # device= torch.device('cuda' if torch.cuda.is_available() else "cpu")
        # transportation_module = OptimalTransport(regularization=0.05, learn_regularization=False, max_iter=1000,
        #                                               stopping_criterion=1e-4, device = None)
                
                
        # z_support, z_query = transportation_module(z_support.cpu().detach(), z_query.cpu().detach())
        # z_support = z_support.cuda()
        # z_query = z_query.cuda()
        
        z_proto = z_support.reshape(self.n_way, self.n_support, -1).mean(1)  # [N,d]
        z_query = z_query.reshape(self.n_way * self.n_query, -1)  # [N*Q,d]
        if self.classification_head == 'consine':
            return self.cosine_similarity(z_query, z_proto) * 10
        else:
            return -self.euclidean_dist(z_query, z_proto)

    def set_pre_train_forward_loss(self, x):
        y_query = torch.from_numpy(np.repeat(range(self.n_way), self.n_query)).long()
        if self.use_cuda:
            y_query = y_query.cuda()
        scores = self.set_pre_train_forward(x)
        return self.loss_fn(scores, y_query)

    def pre_train_loop(self, epoch, train_loader, optimizer):
        optimizer = torch.optim.Adam([{'params': self.feature_extractor.parameters(), 'lr': 1e-3}])
        print_freq = getattr(self, 'print_freq', 10)
        avg_loss = 0
        loss1 = []
        for i, (x, y) in enumerate(train_loader):
        # for i, (x, y) in enumerate(zip(train_loader, test_loader)):
            if self.use_cuda:
                x = x.cuda()
            self.n_query = x.size(1) - self.n_support  # x:[N, S+Q, n_channel, h, w]
            self.n_way = x.size(0)
            xx = x.reshape([x.shape[0] * x.shape[1], *x.shape[2:]])  # x:[N*(S+Q),n_channel,h,w]
            with torch.no_grad():
                x_pre = self.pre_feature_extractor(xx)
                x_ssl = self.ssl_feature_extractor(xx)
                x_aggregation = nn.functional.normalize(torch.cat([x_pre, x_ssl], dim=1), dim=1)
                similarity = torch.sum(torch.unsqueeze(x_aggregation, dim=0) * torch.unsqueeze(x_aggregation, dim=1),
                                       dim=2)
                for index in range(similarity.shape[0]):
                    similarity[index, index] = 0
                D = torch.diag(torch.sum(similarity, dim=1) ** -0.5)
                A = D @ similarity @ D
            if self.use_cuda:
                augment = (self.alpha * torch.eye(A.shape[0], A.shape[0]).cuda() + A) ** self.gamma
            else:
                augment = (self.alpha * torch.eye(A.shape[0], A.shape[0]) + A) ** self.gamma
            
            # 特征提取 + GCN 处理
            z_all = augment @ self.feature_extractor(xx)  # (N*(S+Q), feat_dim)
            z_all = self.apply_gcn(z_all)  # 应用 GCN，输出维度不变
            
            z_all = z_all.reshape(self.n_way, self.n_support + self.n_query, -1)
            z_support = z_all[:, :self.n_support]
            z_query = z_all[:, self.n_support:]
            z_support = self.projection_mlp_1(z_support)
            z_query = self.projection_mlp_1(z_query)
            z_proto = z_support.reshape(self.n_way, self.n_support, -1).mean(1)  # [N,d]
            z_query = z_query.reshape(self.n_way * self.n_query, -1)  # [N*Q,d]
            y_query = torch.from_numpy(np.repeat(range(self.n_way), self.n_query)).long()
            if self.use_cuda:
                y_query = y_query.cuda()
            scores = self.cosine_similarity(z_query, z_proto) * 10

            optimizer.zero_grad()
            loss = self.set_pre_train_forward_loss(x)
            # self.loss_fn(scores, y_query)+
            # loss.requires_grad_(True)
            loss.backward()
            optimizer.step()
            loss1.append(loss.cpu().detach().numpy())
            avg_loss = avg_loss + loss.item()
            if self.verbose and (i % print_freq) == 0:
                print('Epoch {:d} | Batch {:d}/{:d} | Loss {:f}'.format(epoch, i, len(train_loader),
                                                                        avg_loss / float(i + 1)))
        if not self.verbose:
            print('Epoch {:d} | Loss {:f}'.format(epoch, avg_loss / float(i + 1)))
        loss1 = np.asarray(loss1)
        # pd.DataFrame(loss1).to_csv(r'loss1.csv', header = None, index = None)
        return avg_loss, loss1

    def pre_train_val_loop(self, test_loader, train_loader, record=None, return_std=False):
        acc_all = []
        iter_num = len(test_loader)
        for i, (x, _) in enumerate(test_loader):
        # for i, (x, y) in enumerate(zip(test_loader, train_loader)):
            if self.use_cuda:
                x = x.cuda()
                # y = y[0].cuda()
            self.n_query = x.size(1) - self.n_support  # x:[N, S+Q, n_channel, h, w]
            self.n_way = x.size(0)
            with torch.no_grad():
                x = x.reshape(self.n_way * (self.n_support + self.n_query), *x.size()[2:])
                z_all = self.feature_extractor.forward(x)
                z_all = z_all.reshape(self.n_way, self.n_support + self.n_query, *z_all.shape[1:])  # [N, S+Q, d]
                z_support = z_all[:, :self.n_support]  # [N, S, d]
                z_query = z_all[:, self.n_support:]  # [N, Q, d]
                
               
                
                
                
                z_proto = z_support.reshape(self.n_way, self.n_support, -1).mean(1)  # [N,d] self.n_support
                z_query = z_query.reshape(self.n_way * self.n_query, -1)  # [N*Q,d]
                feature_tsne = z_query.view(z_query.size(0), -1)
                feature1 = np.vstack(feature_tsne.cpu().numpy())
                
                
                scores = self.cosine_similarity(z_query, z_proto)
                y_query = np.repeat(range(self.n_way), self.n_query)  # [0 0 0 1 1 1 2 2 2 3 3 3 4 4 4]
                label = np.vstack(y_query)
                topk_scores, topk_labels = scores.data.topk(1, 1, True, True)  # top1, dim=1, largest, sorted
                topk_ind = topk_labels.cpu().numpy()  # index of topk
                acc_all.append(np.sum(topk_ind[:, 0] == y_query) / len(y_query) * 100)
        acc_all = np.asarray(acc_all)
        pd.DataFrame(acc_all).to_csv(r'pre_train_test.csv', header = None, index = None)
        # pd.DataFrame(acc_all).to_csv(r'pre_train_test.csv', header = None, index = None)
        pd.DataFrame(feature1).to_csv(r'feature1.csv', header = None, index = None)
        pd.DataFrame(label).to_csv(r'label1.csv', header = None, index = None)
        
        
        acc_mean = np.mean(acc_all)
        acc_std = np.std(acc_all)
        if self.verbose:
            print('%d Test Acc = %4.2f%% +- %4.2f%%' % (iter_num, acc_mean, 1.96 * acc_std / np.sqrt(iter_num)))
        if return_std:
            return acc_mean, acc_std
        else:
            return acc_mean, acc_all
        
    def pre_train_test_loop(self, test_loader, train_loader, record=None, return_std=False):
        acc_all = []
        iter_num = len(test_loader)
        feature_proto = []
        feature_query = []
        all_preds = []
        all_truths = []
        for i, (x, _) in enumerate(test_loader):
        # for i, (x, y) in enumerate(zip(test_loader, train_loader)):
            if self.use_cuda:
                x = x.cuda()
                # y = y[0].cuda()
            self.n_query = x.size(1) - self.n_support  # x:[N, S+Q, n_channel, h, w]
            self.n_way = x.size(0)
            with torch.no_grad():
                x = x.reshape(self.n_way * (self.n_support + self.n_query), *x.size()[2:])
                z_all = self.feature_extractor.forward(x)
                z_all = z_all.reshape(self.n_way, self.n_support + self.n_query, *z_all.shape[1:])  # [N, S+Q, d]
                z_support = z_all[:, :self.n_support]  # [N, S, d]
                z_query = z_all[:, self.n_support:]  # [N, Q, d]

                # 在调用 Optimal Transport 之前先应用 GCN（ResNet -> GCN -> OT）
                # 将 support/query 展平以供 GCN 处理
                z_support_flat = z_support.reshape(self.n_way * self.n_support, -1)  # [N*S, d]
                z_query_flat = z_query.reshape(self.n_way * self.n_query, -1)       # [N*Q, d]

                if self.use_gcn:
                    concat = torch.cat([z_support_flat, z_query_flat], dim=0)  # [N*(S+Q), d]
                    concat = self.apply_gcn(concat)  # 应用 GCN
                    z_support_flat = concat[:z_support_flat.shape[0]]
                    z_query_flat = concat[z_support_flat.shape[0]:]

                # 现在将 GCN 输出送入 Optimal Transport（OT 在 CPU 上计算，保持原逻辑）
                transportation_module = OptimalTransport(regularization=0.05, learn_regularization=False, max_iter=1000,
                                                        stopping_criterion=1e-4, device=None)

                z_support_ot, z_query_ot = transportation_module(z_support_flat.cpu().detach(), z_query_flat.cpu().detach())

                # 将 OT 输出放回原形状以继续后续处理
                z_support = z_support_ot.reshape(self.n_way, self.n_support, -1)
                z_query = z_query_ot.reshape(self.n_way * self.n_query, -1)
                
                
                
                z_proto = z_support.reshape(self.n_way, self.n_support, -1).mean(1)  # [N,d]
                z_query = z_query.reshape(self.n_way * self.n_query, -1)  # [N*Q,d]
                
                feature_tsne_proto = z_proto.view(z_proto.size(0), -1)
                feature_proto = np.vstack(feature_tsne_proto.cpu().numpy())
                
                
                feature_tsne_query = z_query.view(z_query.size(0), -1)
                feature_query = np.vstack(feature_tsne_query.cpu().numpy())
                
                scores = self.cosine_similarity(z_query, z_proto)
                y_query = np.repeat(range(self.n_way), self.n_query)  # [0 0 0 1 1 1 2 2 2 3 3 3 4 4 4]
                
                topk_scores, topk_labels = scores.data.topk(1, 1, True, True)  # top1, dim=1, largest, sorted
                topk_ind = topk_labels.cpu().numpy()  # index of topk, shape [N*Q,1]
                preds = topk_ind[:, 0].astype(int).tolist()
                truths = y_query.tolist()
                all_preds.extend(preds)
                all_truths.extend(truths)
                acc_all.append(np.sum(np.array(preds) == np.array(truths)) / len(truths) * 100)
                print(acc_all)
            labels = ['BPH1', 'MS1', 'ZC1', 'Other'][:self.n_way]
            confusion = ConfusionMatrix(num_classes=self.n_way, labels=labels)
            # update expects (preds, labels) as iterables of ints; use aggregated lists across episodes
            confusion.update(all_preds, all_truths)
        confusion.plot()
        confusion.summary()
        acc_all = np.asarray(acc_all)
        pd.DataFrame(scores).to_csv(r'scores.csv', header = None, index = None)
        pd.DataFrame(acc_all).to_csv(r'pre_train_test.csv', header = None, index = None)
        # pd.DataFrame(acc_all).to_csv(r'pre_train_test.csv', header = None, index = None)
        pd.DataFrame(feature_proto).to_csv(r'feature_proto.csv', header = None, index = None)
        pd.DataFrame(feature_query).to_csv(r'feature_query.csv', header = None, index = None)
        pd.DataFrame(all_truths).to_csv(r'label1.csv', header = None, index = None)
        pd.DataFrame(all_preds).to_csv(r'preds1.csv', header = None, index = None)
        
        
        acc_mean = np.mean(acc_all)
        acc_std = np.std(acc_all)
        if self.verbose:
            print('%d Test Acc = %4.2f%% +- %4.2f%%' % (iter_num, acc_mean, 1.96 * acc_std / np.sqrt(iter_num)))
        if return_std:
            return acc_mean, acc_std
        else:
            return acc_mean
        
        
        
        

    def f(self, x):
        # x:[N*(S+Q),n_channel,h,w]
        x = self.feature_extractor(x)
        x = self.projection_mlp_1(x)
        x = self.projection_mlp_2(x)
        return x

    def h(self, x):
        # x:[N*(S+Q),2048]
        x = self.prediction_mlp(x)
        return x

    def D(self, p, z):
        z = z.detach()
        p = torch.nn.functional.normalize(p, dim=1)
        z = torch.nn.functional.normalize(z, dim=1)
        return -(p * z).sum(dim=1).mean()

    def data_augmentation(self, img):
        # x:[n_channel,h,w], torch.Tensor
        x = transforms.RandomResizedCrop(self.image_size, interpolation=Image.BICUBIC)(img)
        x = transforms.RandomHorizontalFlip()(x)
        if np.random.random() < 0.8:
            x = transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)(x)
        else:
            x = transforms.RandomGrayscale(p=1.0)(x)
        x = transforms.GaussianBlur((5, 5))(x)
        return x

    def contrastive_loss(self, x):
        # x:[N*(S+Q),n_channel,h,w]
        x1 = x.clone()
        x2 = x.clone()
        for index in range(x.shape[0]):
            x1[index] = self.data_augmentation(x[index])
            x2[index] = self.data_augmentation(x[index])
        z1, z2 = self.f(x1), self.f(x2)
        p1, p2 = self.h(z1), self.h(z2)
        loss = self.D(p1, z2) / 2 + self.D(p2, z1) / 2
        return loss

    def ssl_train_loop(self, epoch, train_loader, optimizer):
        self.train()
        optimizer = torch.optim.Adam([{'params': self.ssl_feature_extractor.parameters(), 'lr': 1e-3},
                                      {'params': self.projection_mlp_1.parameters(), 'lr': 1e-3},
                                      {'params': self.projection_mlp_2.parameters(), 'lr': 1e-3},
                                      {'params': self.prediction_mlp.parameters(), 'lr': 1e-3}, ])
        print_freq = 10
        avg_loss = 0
        for i, (x, _) in enumerate(train_loader):  # x:[N, S+Q, n_channel, h, w]
            if self.use_cuda:
                x = x.cuda()
            x = x.reshape([x.shape[0] * x.shape[1], *x.shape[2:]])  # x:[N*(S+Q),n_channel,h,w]
            x_ssl = torch.nn.functional.normalize(self.ssl_feature_extractor(x), dim=1)
            x_pre = torch.nn.functional.normalize(self.feature_extractor(x).detach(), dim=1)
            loss = self.contrastive_loss(x) - torch.mean(torch.sum((x_ssl * x_pre), dim=1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            avg_loss = avg_loss + loss.item()
            if self.verbose and (i % print_freq) == 0:
                print('Epoch {:d} | Batch {:d}/{:d} | Loss {:f}'.format(epoch, i, len(train_loader),
                                                                        avg_loss / float(i + 1)))
        if not self.verbose:
            print('Epoch {:d} | Loss {:f}'.format(epoch, avg_loss / float(i + 1)))

    def ssl_test_loop(self, test_loader, record=None, return_std=False):
        acc_all = []
        iter_num = len(test_loader)
        for i, (x, _) in enumerate(test_loader):
            if self.use_cuda:
                x = x.cuda()
            self.n_query = x.size(1) - self.n_support  # x:[N, S+Q, n_channel, h, w]
            self.n_way = x.size(0)
            with torch.no_grad():
                x = x.reshape(self.n_way * (self.n_support + self.n_query), *x.size()[2:])
                z_all = self.ssl_feature_extractor.forward(x)
                z_all = z_all.reshape(self.n_way, self.n_support + self.n_query, *z_all.shape[1:])  # [N, S+Q, d]
                z_support = z_all[:, :self.n_support]  # [N, S, d]
                z_query = z_all[:, self.n_support:]  # [N, Q, d]
                z_proto = z_support.reshape(self.n_way, self.n_support, -1).mean(1)  # [N,d]
                z_query = z_query.reshape(self.n_way * self.n_query, -1)  # [N*Q,d]
                scores = self.cosine_similarity(z_query, z_proto)
                y_query = np.repeat(range(self.n_way), self.n_query)  # [0 0 0 1 1 1 2 2 2 3 3 3 4 4 4]
                topk_scores, topk_labels = scores.data.topk(1, 1, True, True)  # top1, dim=1, largest, sorted
                topk_ind = topk_labels.cpu().numpy()  # index of topk
                acc_all.append(np.sum(topk_ind[:, 0] == y_query) / len(y_query) * 100)
        acc_all = np.asarray(acc_all)
        pd.DataFrame(acc_all).to_csv(r'ssl_test.csv', header = None, index = None)
        acc_mean = np.mean(acc_all)
        acc_std = np.std(acc_all)
        if self.verbose:
            print('%d Test Acc = %4.2f%% +- %4.2f%%' % (iter_num, acc_mean, 1.96 * acc_std / np.sqrt(iter_num)))
        if return_std:
            return acc_mean, acc_std
        else:
            return acc_mean

    def set_forward(self, x):
        z_support, z_query = self.parse_feature(x)
        z_support = self.projection_mlp_1(z_support)
        z_query = self.projection_mlp_1(z_query)
        z_proto = z_support.reshape(self.n_way, self.n_support, -1).mean(1)  # [N,d]
        z_query = z_query.reshape(self.n_way * self.n_query, -1)  # [N*Q,d]
        if self.classification_head == 'consine':
            return self.cosine_similarity(z_query, z_proto) * 10
        else:
            return -self.euclidean_dist(z_query, z_proto)

    def set_forward_loss(self, x):
        y_query = torch.from_numpy(np.repeat(range(self.n_way), self.n_query)).long()
        if self.use_cuda:
            y_query = y_query.cuda()
        scores = self.set_forward(x)
        return self.loss_fn(scores, y_query)

    def meta_train_loop(self, epoch, train_loader, optimizer):
        self.train()
        self.pre_feature_extractor = copy.deepcopy(self.feature_extractor)
        optimizer = torch.optim.Adam([{'params': self.feature_extractor.parameters(), 'lr': 1e-3},
                                      {'params': self.projection_mlp_1.parameters(), 'lr': 1e-3},
                                      {'params': self.alpha, 'lr': 1e-3}])
        print_freq = 10
        avg_loss = 0
        for i, (x, _) in enumerate(train_loader):  # x:[N, S+Q, n_channel, h, w]
            self.n_query = x.size(1) - self.n_support  # x:[N, S+Q, n_channel, h, w]
            self.n_way = x.size(0)
            if self.use_cuda:
                x = x.cuda()
            xx = x.reshape([x.shape[0] * x.shape[1], *x.shape[2:]])  # x:[N*(S+Q),n_channel,h,w]
            with torch.no_grad():
                x_pre = self.pre_feature_extractor(xx)
                x_ssl = self.ssl_feature_extractor(xx)
                x_aggregation = nn.functional.normalize(torch.cat([x_pre, x_ssl], dim=1), dim=1)
                similarity = torch.sum(torch.unsqueeze(x_aggregation, dim=0) * torch.unsqueeze(x_aggregation, dim=1),
                                       dim=2)
                for index in range(similarity.shape[0]):
                    similarity[index, index] = 0
                D = torch.diag(torch.sum(similarity, dim=1) ** -0.5)
                A = D @ similarity @ D
            if self.use_cuda:
                augment = (self.alpha * torch.eye(A.shape[0], A.shape[0]).cuda() + A) ** self.gamma
            else:
                augment = (self.alpha * torch.eye(A.shape[0], A.shape[0]) + A) ** self.gamma
            z_all = augment @ self.feature_extractor(xx)
            z_all = z_all.reshape(self.n_way, self.n_support + self.n_query, -1)
            z_support = z_all[:, :self.n_support]
            z_query = z_all[:, self.n_support:]
            z_support = self.projection_mlp_1(z_support)
            z_query = self.projection_mlp_1(z_query)
            z_proto = z_support.reshape(self.n_way, self.n_support, -1).mean(1)  # [N,d]
            z_query = z_query.reshape(self.n_way * self.n_query, -1)  # [N*Q,d]
            y_query = torch.from_numpy(np.repeat(range(self.n_way), self.n_query)).long()
            if self.use_cuda:
                y_query = y_query.cuda()
            scores = self.cosine_similarity(z_query, z_proto) * 10
            loss = self.loss_fn(scores, y_query) + self.set_forward_loss(x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            avg_loss = avg_loss + loss.item()
            if self.verbose and (i % print_freq) == 0:
                print('Epoch {:d} | Batch {:d}/{:d} | Loss {:f}'.format(epoch, i, len(train_loader),
                                                                        avg_loss / float(i + 1)))
        if not self.verbose:
            print('Epoch {:d} | Loss {:f}'.format(epoch, avg_loss / float(i + 1)))
        return avg_loss
