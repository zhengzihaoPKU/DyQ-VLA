import collections
import numpy as np
import os
import robosuite
import xml.etree.ElementTree as ET
from copy import copy
from robosuite.models.objects import MujocoObject

class ObjectPropertySampler:

    def __init__(self, name, mujoco_objects=None):
        self.name = name
        if mujoco_objects is None:
            self.mujoco_objects = []
        else:
            self.mujoco_objects = [mujoco_objects] if isinstance(mujoco_objects, MujocoObject) else copy(mujoco_objects)

    def add_objects(self, mujoco_objects):
        mujoco_objects = [mujoco_objects] if isinstance(mujoco_objects, MujocoObject) else mujoco_objects
        for obj in mujoco_objects:
            assert obj not in self.mujoco_objects, "Object '{}' already in sampler!".format(obj.name)
            self.mujoco_objects.append(obj)

    def reset(self):
        self.mujoco_objects = []

    def sample(self, predicate_name=None):
        raise NotImplementedError

class OpenCloseSampler(ObjectPropertySampler):

    def __init__(self, name, state_type, mujoco_objects=None, joint_ranges=(0.0, 0.0)):
        assert state_type in ['open', 'close']
        self.state_type = state_type
        self.joint_ranges = joint_ranges
        assert self.joint_ranges[0] <= self.joint_ranges[1]
        super().__init__(name, mujoco_objects)

    def sample(self):
        return np.random.uniform(high=self.joint_ranges[1], low=self.joint_ranges[0])

class TurnOnOffSampler(ObjectPropertySampler):

    def __init__(self, name, state_type, mujoco_objects=None, joint_ranges=(0.0, 0.0)):
        assert state_type in ['turnon', 'turnoff']
        self.state_type = state_type
        self.joint_ranges = joint_ranges
        assert self.joint_ranges[0] <= self.joint_ranges[1]
        super().__init__(name, mujoco_objects)

    def sample(self):
        return np.random.uniform(high=self.joint_ranges[1], low=self.joint_ranges[0])
