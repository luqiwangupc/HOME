import random
import csv
import numpy as np
import math as mt
import numpy as np

data= []
ud=[]
k = 0
subtask=[]

with open("../data/user_data.csv", 'r') as file:
    csv_reader = csv.reader(file)
    # 遍历CSV文件的每一行
    for row in csv_reader:
        # 在此处处理每一行的数据
        ud.append(row)
    subtask = np.array(ud[-1], dtype=int)
    print(len(ud[4]))


x = []
y = []
z = []
for i in range(len(subtask)):
    a= random.uniform(-100, 100)
    b= random.uniform(-100, 100)
    distance = mt.sqrt(a ** 2 + b ** 2)
    if distance <= 10000:
        # 坐标在圆内
        for j in range(subtask[i]):
            x.append(a)
            y.append(b)
            z.append(0)
    else:
        for j in range(subtask[i]):
            x.append(random.uniform(-70, 70))
            y.append(random.uniform(-70, 70))
            z.append(0)

UT = [x, y, z]
UT = np.transpose(UT)

        # L = list(map(list, zip(*UserData)))
np.savetxt("UT_LC.csv", UT, delimiter=',')
# global_dict.set_value('subtask', subtask)

# print(data)
# np.savetxt("user_data.csv", data, delimiter=',')
# with open("UT_LC.csv","w") as f:
#     for row in data:
#         temp_str = ",".join(str(x) for x in row)
#         f.write(temp_str)
#         f.write("\n")