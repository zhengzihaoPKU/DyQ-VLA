import cloudpickle
import ctypes
import gym
import numpy as np
import numpy as np
import warnings
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from multiprocessing import Array, Pipe, connection
from multiprocessing.context import Process
from typing import Any, Callable, List, Optional, Tuple, Union
gym_old_venv_step_type = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
gym_new_venv_step_type = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
warnings.simplefilter('once', DeprecationWarning)
_NP_TO_CT = {np.bool_: ctypes.c_bool, np.uint8: ctypes.c_uint8, np.uint16: ctypes.c_uint16, np.uint32: ctypes.c_uint32, np.uint64: ctypes.c_uint64, np.int8: ctypes.c_int8, np.int16: ctypes.c_int16, np.int32: ctypes.c_int32, np.int64: ctypes.c_int64, np.float32: ctypes.c_float, np.float64: ctypes.c_double}

def deprecation(msg: str) -> None:
    warnings.warn(msg, category=DeprecationWarning, stacklevel=2)

class CloudpickleWrapper(object):

    def __init__(self, data: Any) -> None:
        self.data = data

    def __getstate__(self) -> str:
        return cloudpickle.dumps(self.data)

    def __setstate__(self, data: str) -> None:
        self.data = cloudpickle.loads(data)
GYM_RESERVED_KEYS = ['metadata', 'reward_range', 'spec', 'action_space', 'observation_space']

class EnvWorker(ABC):

    def __init__(self, env_fn: Callable[[], gym.Env]) -> None:
        self._env_fn = env_fn
        self.is_closed = False
        self.result: Union[gym_old_venv_step_type, gym_new_venv_step_type, Tuple[np.ndarray, dict], np.ndarray]
        self.is_reset = False

    @abstractmethod
    def get_env_attr(self, key: str) -> Any:
        pass

    @abstractmethod
    def set_env_attr(self, key: str, value: Any) -> None:
        pass

    def send(self, action: Optional[np.ndarray]) -> None:
        if hasattr(self, 'send_action'):
            deprecation('send_action will soon be deprecated. Please use send and recv for your own EnvWorker.')
            if action is None:
                self.is_reset = True
                self.result = self.reset()
            else:
                self.is_reset = False
                self.send_action(action)

    def recv(self) -> Union[gym_old_venv_step_type, gym_new_venv_step_type, Tuple[np.ndarray, dict], np.ndarray]:
        if hasattr(self, 'get_result'):
            deprecation('get_result will soon be deprecated. Please use send and recv for your own EnvWorker.')
            if not self.is_reset:
                self.result = self.get_result()
        return self.result

    @abstractmethod
    def reset(self, **kwargs: Any) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
        pass

    def step(self, action: np.ndarray) -> Union[gym_old_venv_step_type, gym_new_venv_step_type]:
        self.send(action)
        return self.recv()

    @staticmethod
    def wait(workers: List['EnvWorker'], wait_num: int, timeout: Optional[float]=None) -> List['EnvWorker']:
        raise NotImplementedError

    def seed(self, seed: Optional[int]=None) -> Optional[List[int]]:
        pass

    @abstractmethod
    def render(self, **kwargs: Any) -> Any:
        pass

    @abstractmethod
    def close_env(self) -> None:
        pass

    def close(self) -> None:
        if self.is_closed:
            return None
        self.is_closed = True
        self.close_env()

class ShArray:

    def __init__(self, dtype: np.generic, shape: Tuple[int]) -> None:
        self.arr = Array(_NP_TO_CT[dtype.type], int(np.prod(shape)))
        self.dtype = dtype
        self.shape = shape

    def save(self, ndarray: np.ndarray) -> None:
        assert isinstance(ndarray, np.ndarray)
        dst = self.arr.get_obj()
        dst_np = np.frombuffer(dst, dtype=self.dtype).reshape(self.shape)
        np.copyto(dst_np, ndarray)

    def get(self) -> np.ndarray:
        obj = self.arr.get_obj()
        return np.frombuffer(obj, dtype=self.dtype).reshape(self.shape)

def _setup_buf(space: gym.Space) -> Union[dict, tuple, ShArray]:
    if isinstance(space, gym.spaces.Dict):
        assert isinstance(space.spaces, OrderedDict)
        return {k: _setup_buf(v) for k, v in space.spaces.items()}
    elif isinstance(space, gym.spaces.Tuple):
        assert isinstance(space.spaces, tuple)
        return tuple([_setup_buf(t) for t in space.spaces])
    else:
        return ShArray(space.dtype, space.shape)

def _worker(parent: connection.Connection, p: connection.Connection, env_fn_wrapper: CloudpickleWrapper, obs_bufs: Optional[Union[dict, tuple, ShArray]]=None) -> None:

    def _encode_obs(obs: Union[dict, tuple, np.ndarray], buffer: Union[dict, tuple, ShArray]) -> None:
        if isinstance(obs, np.ndarray) and isinstance(buffer, ShArray):
            buffer.save(obs)
        elif isinstance(obs, tuple) and isinstance(buffer, tuple):
            for o, b in zip(obs, buffer):
                _encode_obs(o, b)
        elif isinstance(obs, dict) and isinstance(buffer, dict):
            for k in obs.keys():
                _encode_obs(obs[k], buffer[k])
        return None
    parent.close()
    env = env_fn_wrapper.data()
    try:
        while True:
            try:
                cmd, data = p.recv()
            except EOFError:
                p.close()
                break
            if cmd == 'step':
                env_return = env.step(data)
                if obs_bufs is not None:
                    _encode_obs(env_return[0], obs_bufs)
                    env_return = (None, *env_return[1:])
                p.send(env_return)
            elif cmd == 'reset':
                retval = env.reset(**data)
                reset_returns_info = isinstance(retval, (tuple, list)) and len(retval) == 2 and isinstance(retval[1], dict)
                if reset_returns_info:
                    obs, info = retval
                else:
                    obs = retval
                if obs_bufs is not None:
                    _encode_obs(obs, obs_bufs)
                    obs = None
                if reset_returns_info:
                    p.send((obs, info))
                else:
                    p.send(obs)
            elif cmd == 'close':
                p.send(env.close())
                p.close()
                break
            elif cmd == 'render':
                p.send(env.render(**data) if hasattr(env, 'render') else None)
            elif cmd == 'seed':
                if hasattr(env, 'seed'):
                    p.send(env.seed(data))
                else:
                    env.reset(seed=data)
                    p.send(None)
            elif cmd == 'getattr':
                p.send(getattr(env, data) if hasattr(env, data) else None)
            elif cmd == 'setattr':
                setattr(env.unwrapped, data['key'], data['value'])
            elif cmd == 'check_success':
                p.send(env.check_success())
            elif cmd == 'get_segmentation_of_interest':
                p.send(env.get_segmentation_of_interest(data))
            elif cmd == 'get_sim_state':
                p.send(env.get_sim_state())
            elif cmd == 'set_init_state':
                obs = env.set_init_state(data)
                p.send(obs)
            else:
                p.close()
                raise NotImplementedError
    except KeyboardInterrupt:
        p.close()

class DummyEnvWorker(EnvWorker):

    def __init__(self, env_fn: Callable[[], gym.Env]) -> None:
        self.env = env_fn()
        super().__init__(env_fn)

    def get_env_attr(self, key: str) -> Any:
        return getattr(self.env, key)

    def set_env_attr(self, key: str, value: Any) -> None:
        setattr(self.env.unwrapped, key, value)

    def reset(self, **kwargs: Any) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
        if 'seed' in kwargs:
            super().seed(kwargs['seed'])
        return self.env.reset(**kwargs)

    @staticmethod
    def wait(workers: List['DummyEnvWorker'], wait_num: int, timeout: Optional[float]=None) -> List['DummyEnvWorker']:
        return workers

    def send(self, action: Optional[np.ndarray], **kwargs: Any) -> None:
        if action is None:
            self.result = self.env.reset(**kwargs)
        else:
            self.result = self.env.step(action)

    def seed(self, seed: Optional[int]=None) -> Optional[List[int]]:
        super().seed(seed)
        try:
            return self.env.seed(seed)
        except (AttributeError, NotImplementedError):
            self.env.reset(seed=seed)
            return [seed]

    def render(self, **kwargs: Any) -> Any:
        return self.env.render(**kwargs)

    def close_env(self) -> None:
        self.env.close()

    def check_success(self):
        return self.env.check_success()

    def get_segmentation_of_interest(self, segmentation_image):
        return self.env.get_segmentation_of_interest(segmentation_image)

    def get_sim_state(self):
        return self.env.get_sim_state()

    def set_init_state(self, init_state):
        return self.env.set_init_state(init_state)

class SubprocEnvWorker(EnvWorker):

    def __init__(self, env_fn: Callable[[], gym.Env], share_memory: bool=False) -> None:
        self.parent_remote, self.child_remote = Pipe()
        self.share_memory = share_memory
        self.buffer: Optional[Union[dict, tuple, ShArray]] = None
        if self.share_memory:
            dummy = env_fn()
            obs_space = dummy.observation_space
            dummy.close()
            del dummy
            self.buffer = _setup_buf(obs_space)
        args = (self.parent_remote, self.child_remote, CloudpickleWrapper(env_fn), self.buffer)
        self.process = Process(target=_worker, args=args, daemon=True)
        self.process.start()
        self.child_remote.close()
        super().__init__(env_fn)

    def get_env_attr(self, key: str) -> Any:
        self.parent_remote.send(['getattr', key])
        return self.parent_remote.recv()

    def set_env_attr(self, key: str, value: Any) -> None:
        self.parent_remote.send(['setattr', {'key': key, 'value': value}])

    def _decode_obs(self) -> Union[dict, tuple, np.ndarray]:

        def decode_obs(buffer: Optional[Union[dict, tuple, ShArray]]) -> Union[dict, tuple, np.ndarray]:
            if isinstance(buffer, ShArray):
                return buffer.get()
            elif isinstance(buffer, tuple):
                return tuple([decode_obs(b) for b in buffer])
            elif isinstance(buffer, dict):
                return {k: decode_obs(v) for k, v in buffer.items()}
            else:
                raise NotImplementedError
        return decode_obs(self.buffer)

    @staticmethod
    def wait(workers: List['SubprocEnvWorker'], wait_num: int, timeout: Optional[float]=None) -> List['SubprocEnvWorker']:
        remain_conns = conns = [x.parent_remote for x in workers]
        ready_conns: List[connection.Connection] = []
        remain_time, t1 = (timeout, time.time())
        while len(remain_conns) > 0 and len(ready_conns) < wait_num:
            if timeout:
                remain_time = timeout - (time.time() - t1)
                if remain_time <= 0:
                    break
            new_ready_conns = connection.wait(remain_conns, timeout=remain_time)
            ready_conns.extend(new_ready_conns)
            remain_conns = [conn for conn in remain_conns if conn not in ready_conns]
        return [workers[conns.index(con)] for con in ready_conns]

    def send(self, action: Optional[np.ndarray], **kwargs: Any) -> None:
        if action is None:
            if 'seed' in kwargs:
                super().seed(kwargs['seed'])
            self.parent_remote.send(['reset', kwargs])
        else:
            self.parent_remote.send(['step', action])

    def recv(self) -> Union[gym_old_venv_step_type, gym_new_venv_step_type, Tuple[np.ndarray, dict], np.ndarray]:
        result = self.parent_remote.recv()
        if isinstance(result, tuple):
            if len(result) == 2:
                obs, info = result
                if self.share_memory:
                    obs = self._decode_obs()
                return (obs, info)
            obs = result[0]
            if self.share_memory:
                obs = self._decode_obs()
            return (obs, *result[1:])
        else:
            obs = result
            if self.share_memory:
                obs = self._decode_obs()
            return obs

    def reset(self, **kwargs: Any) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
        if 'seed' in kwargs:
            super().seed(kwargs['seed'])
        self.parent_remote.send(['reset', kwargs])
        result = self.parent_remote.recv()
        if isinstance(result, tuple):
            obs, info = result
            if self.share_memory:
                obs = self._decode_obs()
            return (obs, info)
        else:
            obs = result
            if self.share_memory:
                obs = self._decode_obs()
            return obs

    def seed(self, seed: Optional[int]=None) -> Optional[List[int]]:
        super().seed(seed)
        self.parent_remote.send(['seed', seed])
        ret = self.parent_remote.recv()
        return ret

    def render(self, **kwargs: Any) -> Any:
        self.parent_remote.send(['render', kwargs])
        return self.parent_remote.recv()

    def close_env(self) -> None:
        try:
            self.parent_remote.send(['close', None])
            self.parent_remote.recv()
            self.process.join()
        except (BrokenPipeError, EOFError, AttributeError):
            pass
        self.process.terminate()

    def check_success(self):
        self.parent_remote.send(['check_success', None])
        return self.parent_remote.recv()

    def get_segmentation_of_interest(self, segmentation_image):
        self.parent_remote.send(['get_segmentation_of_interest', segmentation_image])
        return self.parent_remote.recv()

    def get_sim_state(self):
        self.parent_remote.send(['get_sim_state', None])
        return self.parent_remote.recv()

    def set_init_state(self, init_state):
        self.parent_remote.send(['set_init_state', init_state])
        obs = self.parent_remote.recv()
        if self.share_memory:
            obs = self._decode_obs()
        return obs

class BaseVectorEnv(object):

    def __init__(self, env_fns: List[Callable[[], gym.Env]], worker_fn: Callable[[Callable[[], gym.Env]], EnvWorker], wait_num: Optional[int]=None, timeout: Optional[float]=None) -> None:
        self._env_fns = env_fns
        self.workers = [worker_fn(fn) for fn in env_fns]
        self.worker_class = type(self.workers[0])
        assert issubclass(self.worker_class, EnvWorker)
        assert all([isinstance(w, self.worker_class) for w in self.workers])
        self.env_num = len(env_fns)
        self.wait_num = wait_num or len(env_fns)
        assert 1 <= self.wait_num <= len(env_fns), f'wait_num should be in [1, {len(env_fns)}], but got {wait_num}'
        self.timeout = timeout
        assert self.timeout is None or self.timeout > 0, f'timeout is {timeout}, it should be positive if provided!'
        self.is_async = self.wait_num != len(env_fns) or timeout is not None
        self.waiting_conn: List[EnvWorker] = []
        self.waiting_id: List[int] = []
        self.ready_id = list(range(self.env_num))
        self.is_closed = False

    def _assert_is_not_closed(self) -> None:
        assert not self.is_closed, f'Methods of {self.__class__.__name__} cannot be called after close.'

    def __len__(self) -> int:
        return self.env_num

    def __getattribute__(self, key: str) -> Any:
        if key in GYM_RESERVED_KEYS:
            return self.get_env_attr(key)
        else:
            return super().__getattribute__(key)

    def get_env_attr(self, key: str, id: Optional[Union[int, List[int], np.ndarray]]=None) -> List[Any]:
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        return [self.workers[j].get_env_attr(key) for j in id]

    def set_env_attr(self, key: str, value: Any, id: Optional[Union[int, List[int], np.ndarray]]=None) -> None:
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        for j in id:
            self.workers[j].set_env_attr(key, value)

    def _wrap_id(self, id: Optional[Union[int, List[int], np.ndarray]]=None) -> Union[List[int], np.ndarray]:
        if id is None:
            return list(range(self.env_num))
        return [id] if np.isscalar(id) else id

    def _assert_id(self, id: Union[List[int], np.ndarray]) -> None:
        for i in id:
            assert i not in self.waiting_id, f'Cannot interact with environment {i} which is stepping now.'
            assert i in self.ready_id, f'Can only interact with ready environments {self.ready_id}.'

    def reset(self, id: Optional[Union[int, List[int], np.ndarray]]=None, **kwargs: Any) -> Union[np.ndarray, Tuple[np.ndarray, Union[dict, List[dict]]]]:
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        for i in id:
            self.workers[i].send(None, **kwargs)
        ret_list = [self.workers[i].recv() for i in id]
        reset_returns_info = isinstance(ret_list[0], (tuple, list)) and len(ret_list[0]) == 2 and isinstance(ret_list[0][1], dict)
        if reset_returns_info:
            obs_list = [r[0] for r in ret_list]
        else:
            obs_list = ret_list
        if isinstance(obs_list[0], tuple):
            raise TypeError('Tuple observation space is not supported. ', 'Please change it to array or dict space')
        try:
            obs = np.stack(obs_list)
        except ValueError:
            obs = np.array(obs_list, dtype=object)
        if reset_returns_info:
            infos = [r[1] for r in ret_list]
            return (obs, infos)
        else:
            return obs

    def step(self, action: np.ndarray, id: Optional[Union[int, List[int], np.ndarray]]=None) -> Union[gym_old_venv_step_type, gym_new_venv_step_type]:
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if not self.is_async:
            assert len(action) == len(id)
            for i, j in enumerate(id):
                self.workers[j].send(action[i])
            result = []
            for j in id:
                env_return = self.workers[j].recv()
                env_return[-1]['env_id'] = j
                result.append(env_return)
        else:
            if action is not None:
                self._assert_id(id)
                assert len(action) == len(id)
                for act, env_id in zip(action, id):
                    self.workers[env_id].send(act)
                    self.waiting_conn.append(self.workers[env_id])
                    self.waiting_id.append(env_id)
                self.ready_id = [x for x in self.ready_id if x not in id]
            ready_conns: List[EnvWorker] = []
            while not ready_conns:
                ready_conns = self.worker_class.wait(self.waiting_conn, self.wait_num, self.timeout)
            result = []
            for conn in ready_conns:
                waiting_index = self.waiting_conn.index(conn)
                self.waiting_conn.pop(waiting_index)
                env_id = self.waiting_id.pop(waiting_index)
                env_return = conn.recv()
                env_return[-1]['env_id'] = env_id
                result.append(env_return)
                self.ready_id.append(env_id)
        return_lists = tuple(zip(*result))
        obs_list = return_lists[0]
        try:
            obs_stack = np.stack(obs_list)
        except ValueError:
            obs_stack = np.array(obs_list, dtype=object)
        other_stacks = map(np.stack, return_lists[1:])
        return (obs_stack, *other_stacks)

    def seed(self, seed: Optional[Union[int, List[int]]]=None) -> List[Optional[List[int]]]:
        self._assert_is_not_closed()
        seed_list: Union[List[None], List[int]]
        if seed is None:
            seed_list = [seed] * self.env_num
        elif isinstance(seed, int):
            seed_list = [seed + i for i in range(self.env_num)]
        else:
            seed_list = seed
        return [w.seed(s) for w, s in zip(self.workers, seed_list)]

    def render(self, **kwargs: Any) -> List[Any]:
        self._assert_is_not_closed()
        if self.is_async and len(self.waiting_id) > 0:
            raise RuntimeError(f'Environments {self.waiting_id} are still stepping, cannot render them now.')
        return [w.render(**kwargs) for w in self.workers]

    def close(self) -> None:
        self._assert_is_not_closed()
        for w in self.workers:
            w.close()
        self.is_closed = True

class DummyVectorEnv(BaseVectorEnv):

    def __init__(self, env_fns: List[Callable[[], gym.Env]], **kwargs: Any) -> None:
        super().__init__(env_fns, DummyEnvWorker, **kwargs)

    def check_success(self):
        return [w.check_success() for w in self.workers]

    def get_segmentation_of_interest(self, segmentation_images):
        return [w.get_segmentation_of_interest(img) for w, img in zip(self.workers, segmentation_images)]

    def get_sim_state(self):
        return [w.get_sim_state() for w in self.workers]

    def set_init_state(self, init_state: Optional[Union[int, List[int], np.ndarray]]=None, id: Optional[Union[int, List[int], np.ndarray]]=None, **kwargs: Any) -> Union[np.ndarray, Tuple[np.ndarray, Union[dict, List[dict]]]]:
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        obs_list = []
        for j, i in enumerate(id):
            obs = self.workers[i].set_init_state(init_state[j])
            obs_list.append(obs)
        obs = np.stack(obs_list)
        return obs

class SubprocVectorEnv(BaseVectorEnv):

    def __init__(self, env_fns: List[Callable[[], gym.Env]], **kwargs: Any) -> None:

        def worker_fn(fn: Callable[[], gym.Env]) -> SubprocEnvWorker:
            return SubprocEnvWorker(fn, share_memory=False)
        super().__init__(env_fns, worker_fn, **kwargs)

    def check_success(self):
        return [w.check_success() for w in self.workers]

    def get_segmentation_of_interest(self, segmentation_images):
        return [w.get_segmentation_of_interest(img) for w, img in zip(self.workers, segmentation_images)]

    def get_sim_state(self):
        return [w.get_sim_state() for w in self.workers]

    def set_init_state(self, init_state: Optional[Union[int, List[int], np.ndarray]]=None, id: Optional[Union[int, List[int], np.ndarray]]=None, **kwargs: Any) -> Union[np.ndarray, Tuple[np.ndarray, Union[dict, List[dict]]]]:
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        obs_list = []
        for j, i in enumerate(id):
            obs = self.workers[i].set_init_state(init_state[j])
            obs_list.append(obs)
        obs = np.stack(obs_list)
        return obs
