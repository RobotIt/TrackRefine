from mots_tracker.config import TrackerConfig
from mots_tracker.tracker import Seg2TrackYOLOSegMemory


def build_tracker(config: TrackerConfig, sequence_name="default"):
    return Seg2TrackYOLOSegMemory(config=config, sequence_name=sequence_name)
