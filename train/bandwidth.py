import random
from model import Model,delay_lc,delay_ec
import numpy as np
import copy
import math as mt

# 梯度下降a, b传输的参数是本地ji的t和服务器计算的t1e-6==0.01 1e0
def bandwidth_decision(power, alpha, frequency_l, frequency_e, omega, learning_rate, max_iter=1000, tol=1e-2):
    bandwidth_model = Model(True, 0)
    # 初始化 alpha 数组，随机在 [0, 1] 之间
    # alpha = []
    # for p in power:
    #     alpha.append(random.uniform(0, 1))
    for iteration in range(max_iter):
        alpha_old = copy.deepcopy(alpha)
        for i in range(len(power)):
            for j in range(len(frequency_l[i])):
                # 计算当前 alpha_ij 的梯度
                _, _,gradient_alpha,_ =delay_ec(power[i], alpha[i], frequency_e[i][j], i, j, power)
                gradient = -(1-omega[i][j])*gradient_alpha

                # 更新当前 alpha_ij
                # alpha_i_new = alpha[i] - learning_rate * gradient
                alpha[i] = alpha[i] - learning_rate * gradient
                alpha[i] = np.clip(alpha[i], 0.5, 1)
                learning_rate = learning_rate * 0.9
                # 确保 power_i 在范围 [0, PM] 内
                # alpha_i_new = np.clip(alpha_i_new, 1e-6, 1)
                # alpha_others = np.delete(alpha, i)
                # while alpha_i_new in alpha_others:
                #     alpha_i_new += learning_rate  # 调整 power_i_new 以避免相等
                #     if alpha_i_new > 1:
                #         alpha_i_new -= 2.2*learning_rate
                # # 将 alpha_ij 限制在 [0, 1] 之间
                # alpha[i] = alpha_i_new

        # 判断收敛性
        if np.linalg.norm(np.array(alpha) - np.array(alpha_old)) < tol:
            break
    # all_alpha = sum(alpha)
    # for i in range(len(alpha)):
    #     alpha[i] = alpha[i] / all_alpha
    # 计算目标函数值
    y,_ = bandwidth_model.objective(power, alpha, frequency_l, frequency_e, omega)

    return alpha, y

if __name__ == "__main__":
    power = [mt.pow(10, 10 / 10), mt.pow(10, 10 / 10), mt.pow(10, 10 / 10)]
    omega = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    frequency_l = [[0.9 * mt.pow(10, 8), 0.1 * mt.pow(10, 8), 0.9 * mt.pow(10, 8)],
                   [0.1 * mt.pow(10, 8), 0.8 * mt.pow(10, 8), 0.1 * mt.pow(10, 8)],
                   [0.3 * mt.pow(10, 8), 0.3 * mt.pow(10, 8), 0.3 * mt.pow(10, 8)]]
    frequency_e = [[1 * mt.pow(10, 9), 0.5 * mt.pow(10, 9), 1 * mt.pow(10, 9)],
                   [0.6 * mt.pow(10, 9), 0.5 * mt.pow(10, 9), 1 * mt.pow(10, 9)],
                   [0.3 * mt.pow(10, 9), 0.8 * mt.pow(10, 9), 1 * mt.pow(10, 9)]]

    alpha, y = bandwidth_decision(power, omega, frequency_l, frequency_e)
    print(alpha, y)
