import random
from typing import List

from model import Model
import numpy as np
from offloading import off_decision
from frequency_lagrange import frequency_le
from bandwidth import bandwidth_decision
from power import find_nash_equilibrium
from pretrain.servers_choose import find_server

from GlobalDict import global_dict
from lr_scheduler.scheduler import MultiStepLR, CosineAnnealingLR

def joint_optimization(max_iter=30, tol=1e-6):
    joint_model = Model(True, 0)
    random.seed(0)
    user_num = 5
    sub_user = global_dict.get_value('sub_user')
    # 初始化
    frequency_l: list[list[float]] = []
    frequency_e: list[list[float]] = []
    omega: list[list[float]] = []
    # omega_final: list[list[float]] = []
    power: list[float] = []
    alpha: list[float] = []
    # FL,FE频率上限值
    FL = global_dict.get_value('f')
    FE = global_dict.get_value('fs')
    PM = global_dict.get_value('power_u')
    for i in range(user_num):
        j = sub_user[i]
        inner_fl = [random.uniform(FL/2, FL)] * j  # 初始化每个内部列表的元素为0-FL,!!!由于要做分母，不能取到0
        inner_fe = [random.uniform(FE/2, FE)] * j  # 初始化每个内部列表的元素为0-FE
        inner_omega = [random.uniform(0, 1)] * j  # 初始化每个内部列表的元素为0-1
        # 全边缘
        # inner_omega = [0] * j
        # 全本地
        # inner_omega = [1] * j
        # omega_final.append(inner_omega)
        # 不协作只有一台服务器
        # if i==0 or i==1 or i==2:
        #     inner_omega = [0] * j
        # else:
        #     inner_omega = [1] * j
        # omega_final.append(inner_omega)
        omega.append(inner_omega)
        alpha.append(random.uniform(0.5,1))
        frequency_l.append(inner_fl)
        frequency_e.append(inner_fe)
        # power.append(random.uniform(0, PM))
        power.append(random.uniform(7, PM))
    # all_alpha=sum(alpha)
    # for i in range(user_num):
    #     alpha[i] = alpha[i]/all_alpha
    y_list = []
    t_list=[]
    y,t_off = joint_model.objective(power, alpha, frequency_l, frequency_e, omega)
    y_list.append(y)
    t_list.append(t_off)
    lr_list=[]
    # multi 5，10,15,20,30。10,20,30
    # scheduler = MultiStepLR(learning_rate=0.01, gamma=0.5, milestones=[5, 10,18, max_iter])
    # scheduler = MultiStepLR(learning_rate=0.01, gamma=0.9, milestones=[5, 10, 15,20,25,max_iter])
    scheduler = CosineAnnealingLR(learning_rate=0.01, T_max=20)
    # lr = 0.008
    for iteration in range(max_iter):
        y_old = y
        lr = scheduler.get_lr()
        scheduler.step()
        print(iteration, lr)
        lr_list.append(lr)
        for i in range(user_num):
            for j in range(sub_user[i]):
                omega, _, _ = off_decision(power, alpha, frequency_l, frequency_e, omega, learning_rate=lr*1e7)
                omega_final = [[1 if x >= 0.5 else 0 for x in sub_lst] for sub_lst in omega]
                frequency_l, frequency_e,_ = frequency_le(power,alpha, frequency_l, frequency_e, omega, learning_rate=lr*1e18)
                power, _ = find_nash_equilibrium(power,alpha, frequency_l, frequency_e, omega, learning_rate=lr*1e7)
                alpha, _ = bandwidth_decision(power, alpha, frequency_l, frequency_e, omega, learning_rate=lr*1e3)
        # 计算目标函数值
        y,t_off = joint_model.objective(power,alpha, frequency_l, frequency_e, omega_final)
        y_list.append(y)
        t_list.append(t_off)
        # 判断收敛性
        # if abs(y - y_old) < tol:
        #     break
    print(lr_list)
    return y_list, y, power,alpha, frequency_l, frequency_e, omega, omega_final,t_list

if __name__ == '__main__':
    sorted_matrix = find_server("data/server_data.csv",0)
    global_dict.set_value("servers_matrix", sorted_matrix)
    y_list, y, power,alpha, frequency_l, frequency_e, omega, omega_final,t_list = joint_optimization()
    print("y_list:",y_list, "y:", y, "power:", power,"alpha:",alpha, "frequency_l:", frequency_l, "frequency_e:", frequency_e,
          "omega:", omega, "omega_final:", omega_final,"t_list:",t_list)