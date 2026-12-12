"""Ownership of decoded CuPy groups shared with a training rank via DLPack."""
from collections import deque
from dataclasses import dataclass
from threading import Lock
from weakref import WeakSet

import torch


@dataclass(eq=False)
class PCMGroup:
    pcm: torch.Tensor
    size_bytes: int
    ready: torch.cuda.Event
    queue: "ResidentQueue"


@dataclass
class PCMView:
    group: PCMGroup
    start: int
    length: int


class ResidentQueue:
    def __init__(self, budget):
        self.budget = budget
        self.groups = WeakSet()
        self.pending = deque()
        self.lock = Lock()
        self.resident_clips = self.spilled_clips = self.peak_bytes = 0

    def admit(self, root):
        # Called by the single decoder thread. Charge the allocation, not the
        # trimmed clip or the number of times a sampler references that clip.
        import cupy
        size = root.data.mem.size
        with self.lock:
            while self.pending and self.pending[0][0].query():
                self.pending.popleft()
            occupied = size + sum(g.size_bytes for g in self.groups)
            if occupied > self.budget:
                return None
        device = root.device.id
        stream = torch.cuda.ExternalStream(cupy.cuda.get_current_stream().ptr, device=device)
        with torch.cuda.device(device), torch.cuda.stream(stream):
            pcm = torch.from_dlpack(root.reshape(-1))
            group = PCMGroup(pcm, size, stream.record_event(), self)
        self.groups.add(group)
        self.peak_bytes = max(self.peak_bytes, occupied)
        return group

    def used(self, group, stream):
        # PyTorch's caching allocator cannot record_stream() a CuPy allocation.
        # Keep the DLPack owner alive until the consuming kernel is finished.
        with self.lock:
            self.pending.append((stream.record_event(), group))

    def close(self):
        for event, _ in self.pending:
            event.synchronize()
        self.pending.clear()


class GroupReader:
    """One reader per decode iterator. Consecutive clips share one allocation."""
    host_chunk_bytes = 32 * 2**20
    def __init__(self, queue):
        self.queue = queue
        self.root = self.group = self.host = None
        self.host_start = 0

    def take(self, pcm):
        root = pcm
        while root.base is not None:
            root = root.base
        if root is not self.root:
            self.root, self.group, self.host = root, None, None
            self.group = self.queue.admit(root)
        start = (pcm.data.ptr - root.data.ptr) // pcm.itemsize
        # A previous group may have retired while the trainer consumed a
        # host chunk. Retry before copying more PCM through system RAM.
        outside = self.host is None or start < self.host_start or start + pcm.size > self.host_start + self.host.size
        if outside and self.host is not None and pcm.shape[1] == 1 and root.data.mem.size <= self.queue.budget:
            self.group = self.queue.admit(root)
            if self.group is not None:
                self.host = None
        if self.group is not None and pcm.shape[1] == 1:
            self.queue.resident_clips += 1
            return PCMView(self.group, start, pcm.shape[0])
        self.queue.spilled_clips += 1
        if self.group is not None:
            return pcm.get()  # stereo uses the existing downmix
        # Mirror opus_gpu's bounded host transfers if the device queue is full.
        if outside:
            self.host_start = start
            count = max(self.host_chunk_bytes // pcm.itemsize, pcm.size)
            self.host = root.reshape(-1)[start:start + count].get()
        offset = start - self.host_start
        return self.host[offset:offset + pcm.size].reshape(pcm.shape)
