import pprint
from collections import UserDict


def singleton(cls):
    instance = {}

    def _singleton(*args, **kwargs):
        if cls not in instance:
            instance[cls] = cls(*args, **kwargs)
        return instance[cls]

    return _singleton


@singleton
class GlobalDict(UserDict):
    def set_value(self, key, value):
        self[key] = value
        return True

    def get_value(self, key):
        return self[key]

    def __missing__(self, key):
        return None


global_dict = GlobalDict()

