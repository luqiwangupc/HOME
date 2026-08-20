# 拉格朗日乘数法求解频率最优解
import random
from typing import List

from model import Model,delay_lc
import numpy as np
import copy
import math as mt

from GlobalDict import global_dict

# 梯度下降a, b传输的参数是本地ji的t和服务器计算的 1e9==0.01 =1e15
# lr=10002
def frequency_le(power,alpha,frequency_l,frequency_e, omega, learning_rate, max_iter=100, tol=1e-2):
    # 初始化 omega 数组，随机在 [0, 1] 之间
    freq_model = Model(True, 0)
    # frequency_l: list[list[float]] = []
    # frequency_e: list[list[float]] = []
    lambda_a: list[list[float]] = []
    lambda_b: list[list[float]] = []
    lambda_c : list[list[float]] = []
    # FL,FE频率上限值
    FL = global_dict.get_value('f')
    FE = global_dict.get_value('fs')
    kappa = global_dict.get_value('k')
    for o in omega:
        # inner_l = [random.uniform(1e-6, FL)] * len(o)  # 初始化每个内部列表的元素为0-FL,!!!由于要做分母，不能取到0
        # inner_e = [random.uniform(1e-6, FE)] * len(o)  # 初始化每个内部列表的元素为0-FE
        inner_lambda = [random.uniform(0, 1)] * len(o)  # 初始化每个内部列表的元素为0-FE
        # frequency_l.append(inner_l)
        # frequency_e.append(inner_e)
        lambda_a.append(inner_lambda)
        lambda_b.append(inner_lambda)
        lambda_c.append(inner_lambda)
    for iteration in range(max_iter):
        fl_old, fe_old = copy.deepcopy(frequency_l), copy.deepcopy(frequency_e)
        for i in range(len(power)):
            for j in range(len(omega[i])):
                # 计算当前 fl_i 和 fe_ij 的梯度,-lc/fl^2，拉格朗日乘数法，下面两个式子都是，由于函数内部已经除以过一遍frequency了，所以梯度外面只除一遍
                grad_fl = -omega[i][j]*delay_lc(frequency_l[i][j], i, j)/frequency_l[i][j]
                # 我们只是为了取lc的值，所以此处还是用delay_lc()，注意这里是除的frequency_e[i][j]  + 2 * lambda_c[i][j] * frequency_l[i][j]
                grad_fe =  -(1-omega[i][j])*delay_lc(frequency_e[i][j], i, j)/frequency_e[i][j]
                # 更新当前 fl_i 和 fe_ij
                frequency_l[i][j] = frequency_l[i][j] - learning_rate * grad_fl
                frequency_e[i][j] = frequency_e[i][j] - learning_rate * grad_fe
                # 约束条件kappa*delay_lc(FL, i, j) * FL**3
                # frequency_l[i][j] = np.minimum(frequency_l[i][j], np.sqrt(FL**2))
                # print(frequency_l[i][j],np.sqrt(kappa * delay_lc(frequency_l[i][j], i, j) * frequency_l[i][j] ** 3))
                frequency_l[i][j] = np.clip(frequency_l[i][j], 1e-6, FL)
                frequency_e[i][j] = np.clip(frequency_e[i][j], 1e-6, FE)

                # 更新lambda_c
                lambda_a[i][j] = lambda_a[i][j] + learning_rate * (frequency_l[i][j]-FL)
                lambda_b[i][j] = lambda_b[i][j] + learning_rate * (frequency_e[i][j]-FE)
                lambda_c[i][j] = lambda_c[i][j] + learning_rate * (
                            frequency_l[i][j] ** 2 - kappa * delay_lc(FL, i, j) * FL ** 3)
                # 拉格朗日乘数应该为负值
                lambda_a[i][j] = np.maximum(lambda_a[i][j], 0)
                lambda_b[i][j] = np.maximum(lambda_b[i][j], 0)
                lambda_c[i][j] = np.maximum(lambda_c[i][j], 0)

                learning_rate = learning_rate * 0.9
            # 判断收敛性
            de_fl = 0
            de_fe = 0
            for i in range(len(frequency_l)):
                for j in range(len(frequency_l[i])):
                    if not isinstance(frequency_l[i][j], float) and isinstance(frequency_e[i][j], float):
                        de_fl = float(frequency_l[i][j])
                        de_fe = float(frequency_e[i][j])
                    de_fl += (frequency_l[i][j] - fl_old[i][j]) ** 2
                    de_fe += (frequency_e[i][j] - fe_old[i][j]) ** 2
            if mt.sqrt(de_fl) < tol and mt.sqrt(de_fe) < tol:
                break
        # if np.linalg.norm(np.array(frequency_l) - np.array(fl_old)) < tol and np.linalg.norm(np.array(frequency_e) - np.array(fe_old)) < tol:
        #     break

    # 计算目标函数值
    y,_ = freq_model.objective(power, alpha, frequency_l, frequency_e, omega)

    return frequency_l,frequency_e, y

if __name__ == '__main__':
    power = [mt.pow(10, 10 / 10), mt.pow(10, 10 / 10), mt.pow(10, 10 / 10)]
    omega = [[0, 1, 1], [0, 1, 1], [1, 1, 1]]
    # global_dict.set_value('power_u', mt.pow(10, 10 / 10))
    # for i in
    frequency_l,frequency_e,y = frequency_le(power, omega)
    print(frequency_l,frequency_e,y)
