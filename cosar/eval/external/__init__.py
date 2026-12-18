from .avconfusebench import AVConfuseBench
from .avhbench import AVHBench
from .avtrace import AVTrace
from .base import Adapter, ExtItem
from .dailyomni import DailyOmni
from .dave import DAVE
from .mmabench import MMABench
from .phostream import PhoStream
from .streamingbench_omni import StreamingBenchOmni
from .videomme import VideoMME
from .worldsense import WorldSense

REGISTRY = {c.name: c for c in (AVTrace, DAVE, MMABench, AVConfuseBench, AVHBench, PhoStream, StreamingBenchOmni,
                                DailyOmni, WorldSense, VideoMME)}


def get_adapter(name, **kw):
    if name not in REGISTRY:
        raise KeyError(f"unknown external benchmark {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name](**kw)
