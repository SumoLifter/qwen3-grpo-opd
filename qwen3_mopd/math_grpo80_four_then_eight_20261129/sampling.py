"""Request only the remaining same-policy groups in each replay queue."""

from collections import Counter, defaultdict, deque
import math

from qwen3_mopd.math_specialized_fixed8_20261123.sampling import SamplingWindow as FixedEightWindow
from qwen3_mopd.math_specialized_fixed8_20261123.sampling import valid_advantage


QUOTA = {'main': 18, 'application': 2, 'functions_precalculus': 2, 'rotation': 2}


class SamplingWindow(FixedEightWindow):
    def __init__(self, target, n, dynamic, overlong, cap):
        assert target == sum(QUOTA.values()) and n == 8 and dynamic and not overlong
        super().__init__(target, n, dynamic, overlong, cap)
        self.lanes = Counter()

    def request_plan(self):
        return {lane: goal - self.lanes[lane] for lane, goal in QUOTA.items() if self.lanes[lane] < goal}

    def add(self, batch, ids):
        row_lanes = [meta["replay_lane"] for meta in batch.non_tensor_batch["extra_info"][::self.n]]
        need = self.request_plan()
        assert all(n <= need.get(lane, 0) for lane, n in Counter(row_lanes).items())
        result, record = super().add(batch, ids)
        for label, lane in zip(record["groups"], row_lanes, strict=True):
            label["replay_lane"] = lane
            if label["effective"]:
                self.lanes[lane] += 1
        record["lane_buffer"] = dict(self.lanes)
        if result is not None:
            assert self.lanes == Counter(QUOTA), self.lanes
            self.lanes.clear()
        return result, record


class AdaptiveLoader:
    def __init__(self, loader, sampling):
        self.dataset = loader.dataset
        self.collate_fn = loader.collate_fn
        self.sampling = sampling
        self.queues = defaultdict(deque)
        self.metadata = self.dataset.dataframe["extra_info"]
        for index, row in enumerate(self.metadata):
            self.queues[row["replay_lane"]].append(index)
        assert set(self.queues) == set(QUOTA)
        self.cursor = 0
        self.batch_start = 0
        self.batch_ids = []
        self.exhausted = False

    def __len__(self):
        return math.ceil(len(self.dataset) / self.sampling.target)

    def __iter__(self):
        while True:
            plan = self.sampling.request_plan()
            if any(not self.queues[lane] for lane in plan):
                self.exhausted = True
                return
            indices = [self.queues[lane].popleft() for lane, count in plan.items()
                       for _ in range(min(count, len(self.queues[lane])))]
            assert indices
            self.batch_start = self.cursor
            self.cursor += len(indices)
            self.batch_ids = [self.metadata[i]["id"] for i in indices]
            yield self.collate_fn([self.dataset[i] for i in indices])

    def state_dict(self):
        return {"adaptive_loader_version": 2, "candidate_cursor": self.cursor,
                "remaining_by_lane": {key: len(queue) for key, queue in self.queues.items()},
                "pending_by_lane": dict(self.sampling.lanes), "r_valid": self.sampling.r_valid,
                "r_step": self.sampling.r_step, "note": "Fresh run with weights-only checkpoints."}
