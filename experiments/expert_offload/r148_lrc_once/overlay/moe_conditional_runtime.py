"""Record routed MoE branches inside an existing CANN ACLGraph capture."""

from contextlib import contextmanager
import ctypes as c
import os

import acl
import torch
import torch_npu
from vllm.logger import logger


_CAPTURE_ACTIVE = 1
_CAPTURE_THREAD_LOCAL = 1
_COND_RESET_EACH_REPLAY = 1
_COND_IF = 0
_HOST_TO_DEVICE = 1
_PTR = c.c_void_p
_PTR_OUT = c.POINTER(_PTR)


class _CondTask(c.Structure):
    _fields_ = [
        ("handle", _PTR),
        ("kind", c.c_int),
        ("size", c.c_uint32),
        ("models", _PTR_OUT),
    ]


def _check(name, code):
    if code:
        raise RuntimeError(f"{name} failed: {code}")


def _api(library, name, *types):
    function = getattr(library, name)
    function.argtypes = types
    function.restype = c.c_int

    def call(*args):
        _check(name, function(*args))

    return call


class ConditionalMoeGraph:
    """Hold child capture resources for the lifetime of the runner's decode graphs."""

    def __init__(self, manager):
        self.manager = manager
        # The native capture boundary must follow every torch operator submission.
        self.child_stream = torch_npu.npu.SyncLaunchStream(device=manager.device)
        with torch.npu.stream(self.child_stream):
            manager.capture_stream(None)
        self.child_pool = torch_npu.npu.memory.MemPool()
        self.overflow_value = torch.ones(1, dtype=torch.int64, pin_memory=True)
        library = c.CDLL("libascendcl.so")
        self._capture_info = _api(library, "aclmdlRICaptureGetInfo", _PTR, c.POINTER(c.c_int), _PTR_OUT)
        self._create_cond = _api(library, "aclmdlRICondHandleCreate", _PTR, c.c_uint32, c.c_int, _PTR_OUT)
        self._cond_pointer = _api(library, "aclmdlRICondHandleGetCondPtr", _PTR, _PTR_OUT)
        self._add_cond = _api(library, "aclmdlRIAddCondTask", _CondTask, _PTR, c.c_uint32)
        self._begin_child = _api(library, "aclmdlRICaptureToModelRIBegin", _PTR, _PTR, c.c_int)
        self._end_child = _api(library, "aclmdlRICaptureEnd", _PTR, _PTR_OUT)

    def register(self, binding, total_routes, cut_routes):
        parent_stream = torch.npu.current_stream(binding.device)
        parent, status = _PTR(), c.c_int()
        self._capture_info(parent_stream.npu_stream, c.byref(status), c.byref(parent))
        if status.value != _CAPTURE_ACTIVE or not parent.value:
            raise RuntimeError("Conditional MoE requires an active full-graph capture")
        condition, condition_address = _PTR(), _PTR()
        self._create_cond(parent, 0, _COND_RESET_EACH_REPLAY, c.byref(condition))
        self._cond_pointer(condition, c.byref(condition_address))

        torch.npu._launch_host_func(
            parent_stream, self._prepare_and_choose,
            (binding, total_routes, cut_routes, condition_address.value),
        )
        branches = (_PTR * 2)()
        self._add_cond(_CondTask(condition, _COND_IF, len(branches), branches), parent_stream.npu_stream, 0)
        return branches[0], branches[1]

    @torch.inference_mode()
    def _prepare_and_choose(self, args):
        binding, total_routes, cut_routes, condition_address = args
        try:
            binding.update_grouped_graph((total_routes, cut_routes, False))
            # A fresh replay defaults to the fit branch. Only overflow needs a device write.
            if binding._pending_grouped_graph_routes is not None:
                stream = self.manager.graph_load_stream
                _check(
                    "conditional flag H2D",
                    acl.rt.memcpy_async(
                        condition_address,
                        self.overflow_value.element_size(),
                        self.overflow_value.data_ptr(),
                        self.overflow_value.element_size(),
                        _HOST_TO_DEVICE,
                        stream.npu_stream,
                    ),
                )
                stream.synchronize()
                binding.start_group_prefetch()
        except Exception:
            logger.exception("Conditional expert graph callback failed for %s", binding.layer_name)
            os._exit(1)

    @contextmanager
    def capture_branch(self, branch):
        # Keep child temporaries out of the parent and eager allocator pools.
        # Both branches and all layers execute serially on this same child stream.
        with torch.npu.stream(self.child_stream), torch_npu.npu.memory.use_mem_pool(self.child_pool):
            stream = self.child_stream.npu_stream
            self._begin_child(stream, branch, _CAPTURE_THREAD_LOCAL)
            try:
                yield
            finally:
                captured = _PTR()
                self._end_child(self.child_stream.npu_stream, c.byref(captured))
                if captured.value != branch:
                    raise RuntimeError("Captured an unexpected conditional subgraph")
