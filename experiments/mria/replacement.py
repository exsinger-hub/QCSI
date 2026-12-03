"""Native deletion, zero-fill, and target-free conditional source replacement.

Per-case schema matches the inputs to results/cohort224/mria/new224.json.
The policies and patient bootstrap for that JSON belong to experiments/analysis.
"""
from .cases import CaseLoader, family, iter_cases
from .common import checkpoint_path, configure, output, parser, write_rows
from .metrics import brain_mask, metric_bundle
from .model import Predictor
import numpy as np


def run(cfg):
    predict = Predictor(checkpoint_path(cfg), cfg['device'], cfg.get('threads', 4))
    loader = CaseLoader(cfg)
    def records():
        for row in iter_cases(cfg, k=3):
            allclean, _, src = loader.load(row)
            target, mask = row['target_modality'], brain_mask(allclean)
            measure = lambda inputs: metric_bundle(predict(inputs, target), allclean[target], mask)
            interventions = {}
            for source in src:
                retained = {s: a for s, a in src.items() if s != source}
                imputed = predict(retained, source)
                interventions[source] = dict(is_corrupted=source == row['designated_source'],
                    native_removal=measure(retained),
                    zero_fill=measure({s: np.zeros_like(a) if s == source else a for s, a in src.items()}),
                    conditional_replacement=measure({s: imputed if s == source else a for s, a in src.items()}))
            yield dict(case_id=row['case_id'], subject_id=row['subject_id'], cohort=row['cohort'], seed=cfg['seed'],
                       role=row['analysis_role'], family=family(row), sources=list(src),
                       designated_source=row['designated_source'], keep_all=measure(src), interventions=interventions)
    path = output(cfg, 'per_case', f"replacement_{cfg['seed']}_{cfg.get('endpoint', 'original')}.jsonl")
    write_rows(path, records())
    return path


if __name__ == '__main__':
    print(run(configure(parser(__doc__).parse_args())))
