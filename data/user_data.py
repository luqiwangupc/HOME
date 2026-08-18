import numpy as np
import random
import math
import csv
from GlobalDict import global_dict

charge=[]#电量
task=[]#任务大小
delay=[]#延迟
userId=[]
data= []
with open('data/Quality of Service 5G.csv', 'r') as file:
    reader = csv.reader(file)
    header = next(reader)
    index_list = [header.index('Application_Type'), header.index('Required_Bandwidth'), header.index('Latency')]
    # print(','.join([header[i] for i in index_list]))
    for row in reader:
        result_list = [row[i] for i in index_list]
        if result_list[0]=='Video_Call':
            if result_list[1][-4:] == 'Mbps':
                task_size = float(result_list[1][:-5])*1024*1024/8*60*random.uniform(0, 60)
            elif result_list[1][-4:] == 'Kbps':
                task_size = float(result_list[1][:-5]) * 1024 / 8 * 60 * random.uniform(0, 60)
        elif result_list[0]=='Voice_Call':
            if result_list[1][-4:] == 'Mbps':
                task_size = float(result_list[1][:-5])*1024*1024/8*60*random.uniform(0, 60)
            elif result_list[1][-4:] == 'Kbps':
                task_size = float(result_list[1][:-5]) * 1024 / 8 * 60 * random.uniform(0, 60)
        elif result_list[0]=='Streaming':
            if result_list[1][-4:] == 'Mbps':
                task_size = float(result_list[1][:-5])*1024*1024/8*60*random.uniform(0, 10)
            elif result_list[1][-4:] == 'Kbps':
                task_size = float(result_list[1][:-5]) * 1024 / 8 * 60 * random.uniform(0, 10)
        elif result_list[0]=='Emergency_Service':
            if result_list[1][-4:] == 'Mbps':
                task_size = float(result_list[1][:-5])*1024*1024/8*60*random.uniform(0, 15)
            elif result_list[1][-4:] == 'Kbps':
                task_size = float(result_list[1][:-5]) * 1024 / 8 * 60 * random.uniform(0, 15)
        elif result_list[0]=='Online_Game':
            if result_list[1][-4:] == 'Mbps':
                task_size = float(result_list[1][:-5])*1024*1024/8*60*random.uniform(0, 120)
            elif result_list[1][-4:] == 'Kbps':
                task_size = float(result_list[1][:-5]) * 1024 / 8 * 60 * random.uniform(0, 120)
        elif result_list[0]=='Background_Download':
            if result_list[1][-4:] == 'Mbps':
                task_size = float(result_list[1][:-5])*1024*1024/8*60*random.uniform(0, 10)
            elif result_list[1][-4:] == 'Kbps':
                task_size = float(result_list[1][:-5]) * 1024 / 8 * 60 * random.uniform(0, 10)
        elif result_list[0]=='Web_Browsing':
            if result_list[1][-4:] == 'Mbps':
                task_size = float(result_list[1][:-5])*1024*1024/8*60*random.uniform(0, 10)
            elif result_list[1][-4:] == 'Kbps':
                task_size = float(result_list[1][:-5]) * 1024 / 8 * 60 * random.uniform(0, 10)
        elif result_list[0]=='IoT_Temperature':
            if result_list[1][-4:] == 'Mbps':
                task_size = float(result_list[1][:-5])*1024*1024/8*60*random.uniform(0, 0.5)
            elif result_list[1][-4:] == 'Kbps':
                task_size = float(result_list[1][:-5]) * 1024 / 8 * 60 * random.uniform(0, 0.5)
        elif result_list[0]=='Video_Streaming':
            if result_list[1][-4:] == 'Mbps':
                task_size = float(result_list[1][:-5])*1024*1024/8*60*random.uniform(0, 120)
            elif result_list[1][-4:] == 'Kbps':
                task_size = float(result_list[1][:-5]) * 1024 / 8 * 60 * random.uniform(0, 120)
        elif result_list[0]=='File_Download':
            if result_list[1][-4:] == 'Mbps':
                task_size = float(result_list[1][:-5])*1024*1024/8*60*random.uniform(0, 10)
            elif result_list[1][-4:] == 'Kbps':
                task_size = float(result_list[1][:-5]) * 1024 / 8 * 60 * random.uniform(0, 10)
        elif result_list[0]=='VoIP_Call':
            if result_list[1][-4:] == 'Mbps':
                task_size = float(result_list[1][:-5])*1024*1024/8*60*random.uniform(0, 30)
            elif result_list[1][-4:] == 'Kbps':
                task_size = float(result_list[1][:-5]) * 1024 / 8 * 60 * random.uniform(0, 30)
        task.append(task_size)
        delay.append(int(result_list[2][:-3])/1000)
        # print(','.join(result_list))
        # print(row[i][:-3] for i in index_list)
k = 0
key=0
subtask=[]
s=0
# ran = random.randint(2, 3)
ran = random.randint(4, 5)
# ran = 1
for i in range(400):
    a = random.randint(20, 100)/100
    if (key+1)%ran != 0:
        b = k
        key += 1
    else:
        s += ran
        subtask.append(ran)
        key = 0
        b = k
        k += 1
        # ran = random.randint(2, 3)
        ran = random.randint(4, 5)
        # ran = 1
    charge.append(a)
    userId.append(b)
if (400-s)!=0 and (400-s)>0:
    subtask.append(400-s)

data.append(userId)
data.append(charge)
data.append(task)
data.append(delay)
data.append(subtask)
print(data)
# global_dict.set_value('subtask', subtask)

# print(data)
# np.savetxt("user_data.csv", data, delimiter=',')
with open("data/user_data_4_5.csv","w") as f:
    for row in data:
        temp_str = ",".join(str(x) for x in row)
        f.write(temp_str)
        f.write("\n")
# def UserData(num_UT):
#     x = []
#     y = []
#     z = []
#     for i in range(num_UT):
#         a = random.uniform(-100, 100)
#         b = random.uniform(-100, 100)
#         distance = math.sqrt(a ** 2 + b ** 2)
#         if distance <= 100:
#             # 坐标在圆内
#             x.append(a)
#             y.append(b)
#         else:
#             x.append(random.uniform(-70, 70))
#             y.append(random.uniform(-70, 70))
#         z.append(0)
#     UT = [x, y, z]
#
#     # L = list(map(list, zip(*UserData)))
#
#     np.savetxt("UT.csv", UT, delimiter=',')


# if __name__ == '__main__':
#     UserData(400)
