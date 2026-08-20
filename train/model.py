import numpy as np
import math as mt
from pretrain.servers_choose import find_server
from GlobalDict import global_dict
import csv


def delay_lc(frequency, i, j):
    user_id = global_dict.get_value('userId')
    task_size = 0
    for m in range(user_id.size):
    # for m in range(9):
        if user_id[m] == i:
            task_size = global_dict.get_value('task')[m + j]/2048
            break
    t_lc = task_size * global_dict.get_value('c_k') / frequency
    return t_lc

def delay_ec(power_i,alpha_i, frequency, i, j, P):
    model=Model()
    user_id = global_dict.get_value('userId')
    task_size = 0
    delay=0
    hu2=0
    for m in range(user_id.size):
    # for m in range(9):
        if user_id[m] == i+1:
            task_size = global_dict.get_value('task')[m + j]/2048
            delay = global_dict.get_value('delay')[m + j]
            hu2 = model.hu(m+j)
            break
    B = global_dict.get_value('BW')
    # hu = global_dict.get_value('hu') - i / 100  # 随着i增大信道状态变差
    AWGN = global_dict.get_value('AWGN')
    # NOMA
    # r = hu2 * power_i / (hu2 * (sum(P)-power_i) + AWGN)
    # if hu2 < 1e-11 or not r or not hu2:
      # print("power_i:", power_i)
      # print(hu2 * power_i,(hu2 * (sum(P)-power_i) + AWGN))
      # print("r:",r)
    # OFDMA
    r = hu2 * power_i / AWGN
    R = alpha_i*B * mt.log2(1 + r)
    t_off = task_size / R
    t_ec = task_size * global_dict.get_value('c_k') / frequency
    servers_matrix = global_dict.get_value("servers_matrix")
    server = find_server("", np.array(servers_matrix))
    # print(server)
    mini_path = server[4][0]
    t_trans = delay
    # print(t_trans)
    t_e = t_off + t_ec + t_trans

    # 算一个power的梯度
    gradient_p = (-hu2 * task_size * np.log(2)/
                  (alpha_i*B*(AWGN+hu2 * power_i)*(np.log(1+hu2 * power_i/AWGN))**2))
    gradient_alpha = -task_size/(np.log(1+hu2 * power_i/AWGN)*alpha_i**2)
    return t_e, gradient_p,gradient_alpha,t_off


class Model(object):
    def __init__(self, Train=True, MaxStep=0):
        # 全局字典定义变量
        # globe.init()

        ## 边缘服务器
        # 坐标
        global_dict.set_value('AP', [0, 0, 5])
        # 天线个数
        global_dict.set_value('BS_Z', 8)
        # CPU频率上限1*10^9 HZ---------服务器由于电量充足，频率不受能量限制
        global_dict.set_value('fs', 1 * mt.pow(10, 9))
        # 信道状态
        global_dict.set_value('hu', 0.8)
        # 一跳的时延
        global_dict.set_value('t_delay', 0.02)
        # # 源服务器ID
        # global_dict.set_value('serverId', 0)
        # # 源服务器cpu占用
        # global_dict.set_value('cpuOccupy', 0.5)
        # # 源服务器内存占用
        # global_dict.set_value('memoryOccupy', 0.3)
        # # 源服务器用户当前个数
        # global_dict.set_value('userNumber', 5)
        # # 最小路径长度
        # global_dict.set_value('shortestPath', 0)

        ## 用户
        # 子任务个数
        global_dict.set_value('task_n', 5)
        # CPU时钟频率1*10^8 HZ---------假设电量低于40%主动充电和被动充电
        global_dict.set_value('f', 5 * mt.pow(10, 8))
        # 用户的发射功率大小the transmission power 10dbm=9.99m\20\30
        global_dict.set_value('power_u', mt.pow(10, 10 / 10))
        # 剩余电量
        global_dict.set_value('charge', 0)
        # 子任务任务大小
        global_dict.set_value('task_size', 0)
        # CPU芯片系数
        global_dict.set_value('k', 1*mt.pow(10, -26))
        # 1byte task uses cpu cycles 750cycles/byte
        global_dict.set_value('c_k', 750)
        # task size(cpu cycles)L_k=c_k*task
        global_dict.set_value('CPU_cycles', 150 * 1024 * 1024)
        # 带宽
        global_dict.set_value('BW', 30 * mt.pow(10, 6))  # The bandwidth is 30MHz，频率谱宽度，带宽
        # 噪声功率谱密度Noise power spectrum density is -174dBm/Hz; 1w=1000mw=10lg(1000mw/1mw) dBm 1w=30dbm
        global_dict.set_value('N', mt.pow(10, ((-174 / 3) / 10)))
        # 路径损耗the path loss at the reference distance D0 = 1m, 3dB;
        global_dict.set_value('Xi', mt.pow(10, (3 / 10)))

        # σ2 = -102dBm 用户的噪声功率AWGN高斯白噪声
        global_dict.set_value('AWGN', mt.pow(10, (-102 / 10)))

        # number of RIS antenna RIS的天线个数
        # global_dict.set_value('N_ris', 100)

        # 路径损耗指数path-loss exponent is α=3
        global_dict.set_value('alpha', 3)
        # 附加衰减系数additional attenuation factor φ is 20 dB
        global_dict.set_value('varphi', mt.pow(10, (20 / 10)))

        # 路径损耗的kappa
        global_dict.set_value('kappa', mt.pow(10, (-30 / 10)))
        # 路径损耗的alpha
        global_dict.set_value('hat_alpha', 2)
        # 成功条件？
        global_dict.set_value('successCon', 0)
        # 16 reflective elements for RIS
        global_dict.set_value('RIS_L', 16)

        # userData = np.loadtxt("../data/user_data.csv", delimiter=",")
        userData=[]
        # 打开CSV文件
        with open("data/user_data.csv", 'r') as file:
            csv_reader = csv.reader(file)

            # 遍历CSV文件的每一行
            for row in csv_reader:
                # 在此处处理每一行的数据
                userData.append(row)
            global_dict.set_value('userId', np.array(userData[0],dtype=int))
            global_dict.set_value('charge', np.array(userData[1],dtype=float))
            global_dict.set_value('task', np.array(userData[2],dtype=float))
            global_dict.set_value('delay', np.array(userData[3],dtype=float))
            global_dict.set_value('sub_user', np.array(userData[4],dtype=int))
        # 坐标
        UT_LC = np.loadtxt("data/UT_LC.csv", delimiter=",")
        global_dict.set_value('UT_LC', UT_LC)

    def SmallFading_G(self,BS_Z, RIS_L):
        # 1j代表-1的平方根，，，小衰落服从瑞利衰落
        SmallFading_G = 1 / np.sqrt(2) * (
                np.random.normal(loc=0, scale=1, size=(BS_Z, RIS_L)) + 1j * np.random.normal(loc=0, scale=1,
                                                                                             size=(BS_Z, RIS_L)))
        return SmallFading_G

    # 瑞利衰落
    def Rayleigh_RU(self, R, UT, RIS_L):
        Rayleigh_RU = 1 / np.sqrt(2) * (
                np.random.normal(loc=0, scale=1, size=(RIS_L, 1)) + 1j * np.random.normal(loc=0, scale=1,
                                                                                          size=(RIS_L, 1)))
        return Rayleigh_RU

    # 路径损耗
    def Channel_RU(self, X, Y, Z, hat_alpha):
        h = np.ones((Z, 1))
        kappa = global_dict.get_value('kappa')
        # hat_alpha = global_dict.get_value('hat_alpha')
        distance = mt.sqrt(mt.pow((X[0] - Y[0]), 2) + mt.pow((X[1] - Y[1]), 2) + mt.pow((X[2] - Y[2]), 2))
        PL = np.sqrt(kappa * mt.pow((distance / 1), -hat_alpha))

        # 我理解了！！！瑞森衰落是LoS和NLoS共同造成的，路径损耗也是两个形式都有的，NLoS乘瑞利衰落是因为瑞利是NLoS多径造成的
        h = h * np.sqrt(5 / (1 + 5)) * PL + np.sqrt(1 / (1 + 5)) * PL * self.Rayleigh_RU(X, Y, Z)

        return h

    def hu(self, uid):
        UT_LC = global_dict.get_value('UT_LC')[uid]
        AP = global_dict.get_value('AP')
        # 8 antennas for AP
        BS_Z = global_dict.get_value('BS_Z')
        # 16 reflective elements for RIS
        RIS_L = global_dict.get_value('RIS_L')

        # received signal for UT
        # h_g = self.Channel_RU(AP, RIS_L, BS_Z)
        h_d = self.Channel_RU( [0, 0, 40], UT_LC, BS_Z,3.5)
        # 用户的信道状态，点积
        UT_link = np.abs(h_d)
        # 不用IRS
        # UT_link = np.abs(h_d)
        hu2 = np.sum(np.abs(UT_link * np.conjugate(UT_link))) # h^2

        # hu2 = np.sum(np.abs(h_d*np.conjugate(np.abs(h_d))))
        return hu2

    # 目标函数
    def objective(self, power,alpha, frequency_l, frequency_e, omega):
        Y = 0
        for i in range(len(power)):
            for j in range(len(frequency_l[i])):
                te, _,_,t_off=delay_ec(power[i],alpha[i],frequency_e[i][j],i, j, power)
                Y = Y + omega[i][j] * delay_lc(frequency_l[i][j], i, j) + (1 - omega[i][j]) *te
        return Y,t_off


if __name__ == '__main__':
    model = Model()
    print(np.sqrt(model.hu(88)))