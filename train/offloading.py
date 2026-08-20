import random
from model import Model,delay_lc,delay_ec
import numpy as np
import copy
import math as mt
from GlobalDict import global_dict
from pretrain.servers_choose import find_server


# 梯度下降a, b传输的参数是本地ji的t和服务器计算的t  0.01 =10000
def off_decision(power, alpha, frequency_l, frequency_e,omega, learning_rate , max_iter=60, tol=1e-2):
    offload_model = Model(True, 0)
    # 初始化 omega 数组，随机在 [0, 1] 之间
    # omega = []
    # for freq in frequency_l:
    #     inner_list = [random.uniform(0, 1)] * len(freq)  # 初始化每个内部列表的元素为0-1
    #     omega.append(inner_list)
    for iteration in range(max_iter):
        omega_old = copy.deepcopy(omega)
        # lr = learning_rate * 0.9
        for i in range(len(power)):
            for j in range(len(frequency_l[i])):
                # 计算当前 omega_ij 的梯度
                te,_,_,_=delay_ec(power[i], alpha[i],frequency_e[i][j], i, j, power)
                gradient = delay_lc(frequency_l[i][j], i, j) - te
                # 更新当前 omega_ij
                omega[i][j] = omega[i][j] - learning_rate * gradient                # 将 omega_ij 限制在 [0, 1] 之间
                # 增加服务器负载
                # servers_matrix = global_dict.get_value("servers_matrix")
                # servers_matrix = find_server("", np.array(servers_matrix))
                # if omega[i][j]<0.5:
                #     if servers_matrix[1][0] >= 1 or servers_matrix[2][0] >= 1:
                #         omega[i][j] = 1
                #         servers_matrix[1][-1] = round(random.uniform(0.1, 0.5), 2)
                #         servers_matrix[2][-1] = round(random.uniform(0.1, 0.5), 2)
                #     else:
                #         servers_matrix[1][0] += 0.01
                #         servers_matrix[2][0] += 0.01
                # global_dict.set_value("servers_matrix", servers_matrix)
                omega[i][j] = np.clip(omega[i][j], 0, 1)

        # 判断收敛性
        de_omega = 0
        for i in range(len(omega)):
            for j in range(len(omega[i])):
                if not isinstance(omega[i][j],float):
                    de_omega = float(omega[i][j])
                de_omega += (omega[i][j]-omega_old[i][j])**2
        if np.sqrt(de_omega) < tol:
            break
        # if np.linalg.norm(np.array(omega) - np.array(omega_old)) < tol:# 只能列表内部等长的时候，因为他是数组
        #     break

    # 计算目标函数值
    y,_ = offload_model.objective(power, alpha, frequency_l, frequency_e, omega)

    omega_finnal = [[1 if x >= 0.5 else 0 for x in sub_lst] for sub_lst in omega]
    return omega,omega_finnal, y

if __name__ == "__main__":
    power = [mt.pow(10, 10 / 10), mt.pow(10, 10 / 10), mt.pow(10, 10 / 10)]
    frequency_l = [[0.9 * mt.pow(10, 8), 0.1 * mt.pow(10, 8), 0.9 * mt.pow(10, 8)],
                   [0.1 * mt.pow(10, 8), 0.8 * mt.pow(10, 8), 0.1 * mt.pow(10, 8)],
                   [0.3 * mt.pow(10, 8), 0.3 * mt.pow(10, 8), 0.3 * mt.pow(10, 8)]]
    frequency_e = [[1 * mt.pow(10, 9), 0.5 * mt.pow(10, 9), 1 * mt.pow(10, 9)],
                   [0.6 * mt.pow(10, 9), 0.5 * mt.pow(10, 9), 1 * mt.pow(10, 9)],
                   [0.3 * mt.pow(10, 9), 0.8 * mt.pow(10, 9), 1 * mt.pow(10, 9)]]
    # global_dict.set_value('power_u', mt.pow(10, 10 / 10))
    # for i in
    omega,omega_finnal,y = off_decision(power,frequency_l, frequency_e)
    print(omega,omega_finnal,y)
