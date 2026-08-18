# '''
# Author: geke 18684706805@163.com
# Date: 2024-05-14 16:17:53
# LastEditors: geke 18684706805@163.com
# LastEditTime: 2024-05-17 09:42:32
# FilePath: \undefinedd:\OneDrive\收纳\particulars\中石大\代码\optimization\pretrain\servers_choose.py
# Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
# '''

# from sklearn.tree import DecisionTreeClassifier
import numpy as np
import csv
from GlobalDict import global_dict
# 找到当前最优服务器
def find_server(filename,serverData):
    if filename!="":
        serverData = np.loadtxt(filename, delimiter=",")
    else:
        serverData = serverData
    # CPU占用、内存占用、该时段平均服务的用户数量，最短路径长度
    # 初始化排序后的矩阵为原始数据
    sorted_matrix = serverData.copy()

    # 对每行进行排序，从第二行（index=1）开始
    for i in range(1, serverData.shape[0]):
        sorted_indices = np.argsort(sorted_matrix[serverData.shape[0]-i])
        sorted_matrix = sorted_matrix[:, sorted_indices]
    # print(serverData)
    # print(sorted_matrix)
    return sorted_matrix

if __name__ == '__main__':
    find_server("../data/server_data.csv",0)
# 有以下数据，每行代表一个服务器的CPU占用、内存占用、该时段平均服务的用户数量，最短路径长度以及是否可被选（0 或 1）
# 数据格式：CPU占用, 内存占用, 该时段平均服务的用户数量，最短路径长度，是否可被选
# data = np.array([
#     [0.5, 0.7, 5, 1, 0],  # CPU占用0.5, 内存占用0.7，用户数量5，最短路径长度1，不是选中 
#     [0.4, 0.6, 4, 0, 1],  # CPU占用0.4, 内存占用0.6，用户数量4，最短路径长度1，不是选中             
#     [0.8, 0.4, 8, 2, 0],  # CPU占用0.8, 内存占用0.4，用户数量8，最短路径长度2，是选中
#     [0.9, 0.3, 3, 2, 0],  # CPU占用0.9, 内存占用0.3，用户数量3，最短路径长度1，是选中
#     [0.3, 0.5, 2, 1, 1],   # CPU占用0.3, 内存占用0.5，用户数量6，最短路径长度3，不是选中
#     [0.6, 0.9, 3, 1, 0],   # CPU占用0.6, 内存占用0.5，用户数量6，最短路径长度3，不是选中
#     [1, 0, 1, 1, 0],
#     [0, 1, 1, 1, 0],
#     [1, 0, 1, 1, 0],
# ])

# 分离特征和标签
# X = data[:, :4]  # 特征：CPU占用、内存占用、该时段平均服务的用户数量
# y = data[:, 4]   # 标签：是否可被选

# 创建决策树分类器
# classifier = DecisionTreeClassifier()

# 训练决策树模型
# classifier.fit(X, y)

# 假设有一只新的鸡需要评估，特征：CPU占用、内存占用、该时段平均服务的用户数量、最短路径长度
# new_chicken = np.array([[0.4, 0.9, 2, 1]])

# 使用决策树预测这只新鸡是否是最优选择
# prediction = classifier.predict(new_chicken)
# print("是否可被选:", "是" if prediction[0] == 1 else "否")

# sorted_matrix = np.sort(data, axis=0)
# print(sorted_matrix)

# globe.set_value('serverId', serverData[0])
# globe.set_value('cpuOccupy', serverData[1])
# globe.set_value('memoryOccupy', serverData[2])
# globe.set_value('userNumber', serverData[3])
# globe.set_value('shortestPath', serverData[4])