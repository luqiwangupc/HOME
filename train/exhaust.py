import random
from typing import List

from model import Model
import numpy as np
from offloading import off_decision
from frequency_lagrange import frequency_le
from power import find_nash_equilibrium
from pretrain.servers_choose import find_server

from GlobalDict import global_dict

def joint_optimization(max_iter=30, tol=1e-6):
    joint_model = Model(True, 0)
    random.seed(0)
    user_num = 10
    sub_user = global_dict.get_value('sub_user')
    # 初始化
    frequency_l: list[list[float]] = []
    frequency_e: list[list[float]] = []
    omega: list[list[float]] = []
    # omega_final: list[list[float]] = []
    power: list[float] = []
    # FL,FE频率上限值
    FL = global_dict.get_value('f')
    FE = global_dict.get_value('fs')
    PM = global_dict.get_value('power_u')
    for i in range(user_num):
        j = sub_user[i]
        inner_fl = [1e-20] * j  # 初始化每个内部列表的元素为0-FL,!!!由于要做分母，不能取到0
        inner_fe = [1e-20] * j  # 初始化每个内部列表的元素为0-FE
        inner_omega = [0] * j  # 初始化每个内部列表的元素为0-1
        omega.append(inner_omega)
        frequency_l.append(inner_fl)
        frequency_e.append(inner_fe)
        power.append(1e-20)
    y_list = []
    # y = joint_model.objective(power, frequency_l, frequency_e, omega)
    y=100000
    y_old = y
    y_list.append(y)
    for iteration in range(max_iter):
        for i in range(user_num):
            for j in range(sub_user[i]):
                for a in range(2):
                    omega[i][j] = a
                    for b in range(1000):
                        frequency_l[i][j] = frequency_l[i][j]+b/1000*FL
                        for c in range(1000):
                            frequency_e[i][j] = frequency_e[i][j]+c/1000*FE
                            for d in range(1000):
                                power[i] = power[i]+d/1000*PM
                                # 计算目标函数值
                                y = joint_model.objective(power, frequency_l, frequency_e, omega)
                                if y<y_old:
                                    y_old = y
                                    y_list.append(y)
        # 判断收敛性
        # if abs(y - y_old) < tol:
        #     break
    return y_list, y_old, power, frequency_l, frequency_e, omega, omega_final

if __name__ == '__main__':
    sorted_matrix = find_server("data/server_data.csv",0)
    global_dict.set_value("servers_matrix", sorted_matrix)
    y_list, y, power, frequency_l, frequency_e, omega, omega_final = joint_optimization()
    print("y_list:",y_list, "y:", y, "power:", power, "frequency_l:", frequency_l, "frequency_e:", frequency_e,
          "omega:", omega, "omega_final:", omega_final)