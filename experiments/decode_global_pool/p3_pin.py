import atexit
import ctypes
import mmap

import torch

lib = ctypes.CDLL("libascendcl.so")
lib.aclrtHostRegisterV2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
regions = []


@atexit.register
def cleanup():
    for obj, ptr in reversed(regions):
        lib.aclrtHostUnregister(ptr)


def chunks(n, size, rows):
    nb = n * size
    assert nb % 4096 == 0
    mem = mmap.mmap(-1, nb, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    mem.madvise(mmap.MADV_NOHUGEPAGE)
    tensor = torch.frombuffer(mem, dtype=torch.uint8).view(n, size)
    addr = tensor.data_ptr()
    ctypes.memset(addr, 0, nb)
    rc = lib.aclrtHostRegisterV2(addr, nb, 0x10000000)
    if rc:
        raise RuntimeError(f"pin {nb} returned {rc}")
    regions.append((mem, addr))
    return tensor.split(rows)
