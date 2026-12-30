"""Zero task reward: the run is pure distillation."""


def compute_score(data_source=None, solution_str=None, ground_truth=None, extra_info=None, **kwargs):
    return 0.0
