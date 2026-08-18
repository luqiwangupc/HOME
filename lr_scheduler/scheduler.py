import math


class BaseLRScheduler:
    def __init__(self, learning_rate):
        self.current_step = 1
        self.learning_rate = learning_rate

    def step(self):
        self.learning_rate = self.learning_rate
        self.current_step += 1

    def get_lr(self):
        return self.learning_rate


class MultiStepLR(BaseLRScheduler):
    def __init__(self, learning_rate, gamma=1, milestones=None, step_per_epoch=None):
        super(MultiStepLR, self).__init__(learning_rate)
        self.gamma = gamma
        self.milestones = milestones
        self.current_milestones_index = 0
        self.step_per_epoch = step_per_epoch
        if self.step_per_epoch is not None and self.milestones is not None:
            raise ValueError("Cannot specify both milestones and step_per_epoch")

    def step(self):
        if self.step_per_epoch is not None:
            if self.current_step % self.step_per_epoch == 0:
                self.learning_rate *= self.gamma
            self.current_step += 1
            return
        if self.milestones is None:
            self.learning_rate = self.learning_rate * self.gamma
        else:
            if self.current_step % self.milestones[self.current_milestones_index] == 0:
                self.learning_rate = self.learning_rate * self.gamma
                self.current_milestones_index += 1
        self.current_step += 1


class CosineAnnealingLR(BaseLRScheduler):
    def __init__(self, learning_rate, T_max, eta_min=0):
        super(CosineAnnealingLR, self).__init__(learning_rate)
        self.T_max = T_max * 2
        self.eta_min = eta_min

    def step(self):
        self.learning_rate = (self.eta_min + (self.learning_rate - self.eta_min) *
                              (1 + math.cos(math.pi * self.current_step / self.T_max)) / 2)
        self.current_step += 1



