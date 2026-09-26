from typing import List

class Expression:

    def __init__(self):
        raise NotImplementedError

    def __call__(self):
        raise NotImplementedError

class UnaryAtomic(Expression):

    def __init__(self):
        pass

    def __call__(self, arg1):
        raise NotImplementedError

class BinaryAtomic(Expression):

    def __init__(self):
        pass

    def __call__(self, arg1, arg2):
        raise NotImplementedError

class MultiarayAtomic(Expression):

    def __init__(self):
        pass

    def __call__(self, *args):
        raise NotImplementedError

class TruePredicateFn(MultiarayAtomic):

    def __init__(self):
        super().__init__()

    def __call__(self, *args):
        return True

class FalsePredicateFn(MultiarayAtomic):

    def __init__(self):
        super().__init__()

    def __call__(self, *args):
        return False

class InContactPredicateFn(BinaryAtomic):

    def __call__(self, arg1, arg2):
        return arg1.check_contact(arg2)

class In(BinaryAtomic):

    def __call__(self, arg1, arg2):
        return arg2.check_contact(arg1) and arg2.check_contain(arg1)

class On(BinaryAtomic):

    def __call__(self, arg1, arg2):
        return arg2.check_ontop(arg1)

class Up(BinaryAtomic):

    def __call__(self, arg1):
        return arg1.get_geom_state()['pos'][2] >= 1.0

class Stack(BinaryAtomic):

    def __call__(self, arg1, arg2):
        return arg1.check_contact(arg2) and arg2.check_contain(arg1) and (arg1.get_geom_state()['pos'][2] > arg2.get_geom_state()['pos'][2])

class PrintJointState(UnaryAtomic):

    def __call__(self, arg):
        print(arg.get_joint_state())
        return True

class Open(UnaryAtomic):

    def __call__(self, arg):
        return arg.is_open()

class Close(UnaryAtomic):

    def __call__(self, arg):
        return arg.is_close()

class TurnOn(UnaryAtomic):

    def __call__(self, arg):
        return arg.turn_on()

class TurnOff(UnaryAtomic):

    def __call__(self, arg):
        return arg.turn_off()
