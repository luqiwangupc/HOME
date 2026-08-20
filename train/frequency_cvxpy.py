import cvxpy as cp
import numpy as np


def optimize_with_cvxpy(k, A, B, C):
    n = len(k)

    # 定义变量
    a = cp.Variable(n, nonneg=True)
    b = cp.Variable(n, nonneg=True)

    # 定义约束
    constraints = [
        a <= A,
        b <= B,
        a ** 2 <= C,
        a > 0,
        b > 0
    ]

    # 定义目标函数
    objective = cp.Minimize(cp.sum(k / a + (1 - k) / b))

    # 定义问题
    problem = cp.Problem(objective, constraints)

    # 求解问题
    problem.solve()

    # 获取结果
    a_opt = a.value
    b_opt = b.value
    y_opt = problem.value

    return a_opt, b_opt, y_opt


# 示例调用
k = np.array([0, 1, 1, 0])
A = 10
B = 20
C = 5

a_opt, b_opt, y_opt = optimize_with_cvxpy(k, A, B, C)
print("Optimal a:", a_opt)
print("Optimal b:", b_opt)
print("Optimal y:", y_opt)
