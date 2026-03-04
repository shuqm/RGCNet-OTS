# -*- coding: utf-8 -*-
"""
Created on Tue Aug 31 22:21:40 2021
yaos
@author: 86130
"""
# 导入模块
import numpy as np
import csv

#import torch.nn.functional as F




import matplotlib.pyplot as plt



from prettytable import PrettyTable

from matplotlib import rcParams

class ConfusionMatrix(object):
    """
    注意，如果显示的图像不全，是matplotlib版本问题
    本例程使用matplotlib-3.2.1(windows and ubuntu)绘制正常
    需要额外安装prettytable库
    """
    def __init__(self, num_classes: int, labels: list):
        self.matrix = np.zeros((num_classes, num_classes))
        self.num_classes = num_classes
        self.labels = labels

    def update(self, preds, labels):
        for p, t in zip(preds, labels):
            self.matrix[p, t] += 1

    def summary(self):
        # calculate accuracy
        sum_TP = 0
        result_rows = []  # 用于存储结果的行
        for i in range(self.num_classes):
            sum_TP += self.matrix[i, i]
        acc = sum_TP / np.sum(self.matrix)
        print("the model accuracy is ", acc)

        # precision, recall, specificity
        table = PrettyTable()
        table.field_names = ["", "Precision", "Recall", "Specificity", "F1_Score"]
        for i in range(self.num_classes):
            TP = self.matrix[i, i]
            FP = np.sum(self.matrix[i, :]) - TP
            FN = np.sum(self.matrix[:, i]) - TP
            TN = np.sum(self.matrix) - TP - FP - FN
            Precision = round(TP / (TP + FP), 3) if TP + FP != 0 else 0.
            Recall = round(TP / (TP + FN), 3) if TP + FN != 0 else 0.
            Specificity = round(TN / (TN + FP), 3) if TN + FP != 0 else 0.
            F1_Score = (2 * Precision * Recall) / (Recall + Precision) if (Recall + Precision) != 0 else 0.0
            table.add_row([self.labels[i], Precision, Recall, Specificity, F1_Score])
            result_rows.append([self.labels[i], Precision, Recall, Specificity, F1_Score])
        print(table)
        # 打印和保存F1-Score列表
        # print("F1-Scores:", self.f1_scores)
        # table.save("test_openpyxl.xlsx")
        # 打印和保存F1-Score列表
        # print("F1-Scores:", self.f1_scores)
        # np.savetxt('f1_scores.txt', result_rows)  # 保存到文件中
    
        with open('result_table.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Label", "Precision", "Recall", "Specificity", "F1_Score"])
            writer.writerows(result_rows)
    def plot(self):
        matrix = self.matrix
        print(matrix)

        proportion = []
        for i in matrix:
            row_sum = np.sum(i)
            for j in i:
                temp = j / row_sum if row_sum != 0 else 0.0
                proportion.append(temp)
        pshow = []
        for i in proportion:
            pt = "%.2f%%" % (i * 100)
            pshow.append(pt)
        proportion = np.array(proportion).reshape(self.num_classes, self.num_classes)
        pshow = np.array(pshow).reshape(self.num_classes, self.num_classes)

        config = {
            "font.family": 'serif',
            "font.serif": ['Times New Roman'],
            "axes.unicode_minus": False,
        }
        rcParams.update(config)

        fig, ax = plt.subplots(figsize=(max(6, self.num_classes * 2), max(5, self.num_classes * 2)))
        im = ax.imshow(proportion, interpolation='nearest', cmap=plt.cm.Purples)
        fig.colorbar(im, ax=ax)
        ax.set_title('Confusion Matrix', fontsize=14)

        tick_marks = np.arange(self.num_classes)
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(self.labels, fontsize=12)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(self.labels, fontsize=12)
        ax.set_xlim(-0.5, self.num_classes - 0.5)
        ax.set_ylim(self.num_classes - 0.5, -0.5)

        iters = np.reshape([[[i, j] for j in range(self.num_classes)] for i in range(self.num_classes)], (matrix.size, 2))
        for i, j in iters:
            if i == j:
                ax.text(j, i, pshow[i, j], va='center', ha='center', fontsize=12, color='red')
            else:
                ax.text(j, i, pshow[i, j], va='center', ha='center', fontsize=12)

        ax.set_xlabel('Predict label', fontsize=16)
        ax.set_ylabel('True label', fontsize=16)
        fig.tight_layout()
        import os
        os.makedirs('图片保存', exist_ok=True)
        fig.savefig('图片保存/confusion matrix.png', dpi=150)
        plt.show()
        plt.close(fig)
        
        
