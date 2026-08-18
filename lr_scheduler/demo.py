from scheduler import MultiStepLR, CosineAnnealingLR
from matplotlib import pyplot as plt

# scheduler = MultiStepLR(learning_rate=1, gamma=0.9, milestones=[10, 30, 60])
scheduler = MultiStepLR(learning_rate=1, gamma=0.9, step_per_epoch=10)
# , step_per_epoch=10
# scheduler = CosineAnnealingLR(learning_rate=1, T_max=50)
lr_list = []
for i in range(60):
    lr = scheduler.get_lr()
    scheduler.step()
    lr_list.append(lr)
    print(lr)
plt.plot(lr_list)
plt.show()

