import numpy as np
from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.utils.mjcf_utils import xml_path_completion

class OnTheGroundPanda(ManipulatorModel):

    def __init__(self, idn=0):
        super().__init__(xml_path_completion('robots/panda/robot.xml'), idn=idn)
        self.set_joint_attribute(attrib='damping', values=np.array((0.1, 0.1, 0.1, 0.1, 0.1, 0.01, 0.01)))

    @property
    def default_mount(self):
        return None

    @property
    def default_gripper(self):
        return 'PandaGripper'

    @property
    def default_controller_config(self):
        return 'default_panda'

    @property
    def init_qpos(self):
        return np.array([0, -0.161037389, 0.0, -2.44459747, 0.0, 2.2267522, np.pi / 4])

    @property
    def base_xpos_offset(self):
        return {'bins': (-0.5, -0.1, 0), 'empty': (-0.6, 0, 0), 'table': lambda table_length: (-0.16 - table_length / 2, 0, 0), 'coffee_table': lambda table_length: (-0.16 - table_length / 2, 0, 0.41), 'living_room_table': lambda table_length: (-0.16 - table_length / 2, 0, 0.42)}

    @property
    def top_offset(self):
        return np.array((0, 0, 1.0))

    @property
    def _horizontal_radius(self):
        return 0.5

    @property
    def arm_type(self):
        return 'single'
