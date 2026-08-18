'''
Author: geke 18684706805@163.com
Date: 2024-05-16 16:47:56
LastEditors: geke 18684706805@163.com
LastEditTime: 2024-05-16 21:49:46
FilePath: \optimization\data\servers_data.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
'''
import numpy as np
import random
import math
server_id=[]
cpu_occupy=[]
memory_occupy=[]
user_number=[]
shortest_path=[]
data= []
server_number=10

for i in range(server_number):
    # 保留两位小数
    a = round(random.uniform(0, 1), 2)
    b = round(random.uniform(0, 1), 2)
    c = random.randint(1, 10)#[1,11]
    cpu_occupy.append(a)
    memory_occupy.append(b)
    user_number.append(c)
    
server_id = [i for i in range(1, server_number+1)]
shortest_path = np.random.randint(0,4,size=server_number).tolist()#[1,4)
data.append(server_id)
data.append(cpu_occupy)
data.append(memory_occupy)
data.append(user_number)
data.append(shortest_path)
print(data)
np.savetxt("server_data.csv", data, delimiter=',')

