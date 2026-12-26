"""Low-rate process, system RAM and device-wide PCIe sampling for Windows."""
import ctypes as c
import csv
import time
from ctypes import wintypes as w


class WorkingSet(c.Structure):
    _fields_ = [('cb', w.DWORD), ('faults', w.DWORD)] + [
        (field, c.c_size_t) for field in
        'peak_ws ws peak_paged paged peak_nonpaged nonpaged commit peak_commit private'.split()]


class Memory(c.Structure):
    _fields_ = [('size', w.DWORD), ('load', w.DWORD)] + [
        (field, c.c_ulonglong) for field in
        'physical available pagefile free_pagefile virtual free_virtual extended'.split()]


class HostSamples:
    def __init__(self, output):
        self.csv = csv.writer(output)
        self.csv.writerow('seconds,cpu_seconds,working_set,private_bytes,system_available,system_total,'
                          'gpu_tx_KiBs,gpu_rx_KiBs'.split(','))
        self.dev = c.c_void_p()
        self.lib = None
        try:
            lib = c.WinDLL('nvml.dll')
            if lib.nvmlInit_v2() == 0:
                self.lib = lib
                if lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(self.dev)) != 0:
                    self.dev = None
        except (OSError, AttributeError):
            self.dev = None

    def pcie(self, direction):
        value = c.c_uint()
        if self.dev and self.lib and hasattr(self.lib, 'nvmlDeviceGetPcieThroughput'):
            if self.lib.nvmlDeviceGetPcieThroughput(self.dev, direction, c.byref(value)) == 0:
                return value.value
        return None

    def sample(self, proc, start):
        h = w.HANDLE(int(proc._handle))
        times = [c.c_ulonglong() for _ in range(4)]
        ws, mem = WorkingSet(), Memory()
        ws.cb, mem.size = c.sizeof(ws), c.sizeof(mem)
        kernel = c.windll.kernel32
        if (kernel.GetProcessTimes(h, *(c.byref(x) for x in times))
                and c.windll.psapi.GetProcessMemoryInfo(h, c.byref(ws), ws.cb)
                and kernel.GlobalMemoryStatusEx(c.byref(mem))):
            self.csv.writerow([time.perf_counter()-start, (times[2].value+times[3].value)/1e7,
                               ws.ws, ws.private, mem.available, mem.physical, self.pcie(0), self.pcie(1)])

    def close(self):
        if self.lib:
            self.lib.nvmlShutdown()
