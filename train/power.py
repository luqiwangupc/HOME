# 博弈论求解频率问题
import random
from typing import List

from model import Model,delay_lc,delay_ec
import numpy as np
import copy
import math as mt

from GlobalDict import global_dict


def cost_function(power_i,alpha_i,frequency_e, i,j,P):
    te, _,_,_ = delay_ec(power_i, alpha_i, frequency_e,i,j,P)
    return te

# 0.01 =10000
def update_p_i(power_i,alpha_i,frequency_e, i,j,P, learning_rate):
    p_others = np.delete(P, i)
    PM = global_dict.get_value('power_u')
    _, gradient_p,_,_ = delay_ec(power_i,alpha_i, frequency_e,i,j,P)
    # 确保 power_i_new 不等于其他所有 power_j
    power_i_new = power_i - learning_rate * gradient_p
    # 确保 power_i 在范围 [0, PM] 内
    power_i_new = max(min(power_i_new, PM), 1e-10)
    # while power_i_new in p_others:
    #     power_i_new += learning_rate  # 调整 power_i_new 以避免相等
    #     if power_i_new > PM:
    #         power_i_new = 1e-10
    return power_i_new

def find_nash_equilibrium(power,alpha,frequency_l,frequency_e, omega, learning_rate=0.01, max_iter=1000, tol=1e-2):
    power_model = Model(True, 0)
    PM = global_dict.get_value('power_u')
    # power = []
    # for p in omega:
    #     power.append(random.uniform(0, PM))
    for _ in range(max_iter):
        power_old = copy.deepcopy(power)
        for i in range(len(omega)):
            for j in range(len(frequency_l[i])):
                power[i] = update_p_i(power[i], alpha[i],frequency_e[i][j], i,j,power, learning_rate)
                learning_rate = learning_rate * 0.9
        if np.linalg.norm(np.array(power) - np.array(power_old)) < tol:
            break
        # 计算目标函数值
    y,_ = power_model.objective(power,alpha, frequency_l, frequency_e, omega)
    return power,y

if __name__ == "__main__":
    omega = [[0, 1, 1], [0, 1, 1], [1, 1, 1]]
    frequency_l = [[0.9 * mt.pow(10, 8), 0.1 * mt.pow(10, 8), 0.9 * mt.pow(10, 8)],
                   [0.1 * mt.pow(10, 8), 0.8 * mt.pow(10, 8), 0.1 * mt.pow(10, 8)],
                   [0.3 * mt.pow(10, 8), 0.3 * mt.pow(10, 8), 0.3 * mt.pow(10, 8)]]
    frequency_e = [[1 * mt.pow(10, 9), 0.5 * mt.pow(10, 9), 1 * mt.pow(10, 9)],
                   [0.6 * mt.pow(10, 9), 0.5 * mt.pow(10, 9), 1 * mt.pow(10, 9)],
                   [0.3 * mt.pow(10, 9), 0.8 * mt.pow(10, 9), 1 * mt.pow(10, 9)]]

    power, y = find_nash_equilibrium(omega, frequency_l, frequency_e)
    print(power, y)

