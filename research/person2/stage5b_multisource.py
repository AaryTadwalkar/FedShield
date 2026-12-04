"""Complete the approved v1 multi-source arms without rerunning Stage 5A."""

import argparse
from pathlib import Path

import torch

from stage5a_evaluate import MULTI, evaluate, write_new
from stage5a_handoff import BANKS, POPULATIONS, ROOT, SEEDS, read, require, verify_archive

POLICY = 'source-boost8x-per-source-confirmation-v1'


def activation_schedule(rounds, sources):
    require(len(sources) == 2 and len(set(sources)) == 2 and set(sources) <= set(BANKS), 'Invalid source roster')
    active = set()
    schedule = {}
    for rid, detail in rounds.items():
        active.update(b for b in sources if detail['banks'][b]['emerging_target_rows'] > 0)
        schedule[rid] = [8 if bank in active else 1 for bank in BANKS]
    return schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('verified_v1_bundle', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    audit = read(ROOT / 'data/versions/stage5a_handoff.json')
    require(verify_archive(args.verified_v1_bundle) == audit['integrity'], 'Verified v1 inputs changed')
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.verified_v1_bundle / 'v1_verified_frozen/handoff_p2/initial_mlp_v1.pt'
    for population in POPULATIONS:
        for seed in SEEDS:
            out = args.output / f'{population}_{MULTI}_{seed}.json'
            if out.exists():
                require(read(out)['policy'] == POLICY, 'Existing output uses another policy')
                continue
            print(f'Starting DEV{population} / seed {seed}', flush=True)
            probe = args.output / 'denominator19_bfv.json' if (population, seed) == (101, 42) else None
            result = evaluate(args.verified_v1_bundle, population, MULTI, seed, checkpoint, probe,
                              multi_policy=activation_schedule)
            write_new(out, result | {'policy': POLICY})
            print(f'Completed DEV{population} / seed {seed}: {result["seconds"]:.2f} s', flush=True)


if __name__ == '__main__':
    main()
