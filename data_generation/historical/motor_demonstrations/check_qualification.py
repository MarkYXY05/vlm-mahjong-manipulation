"""Exercise rejection gates against an accepted recorded demonstration."""
import argparse
import numpy as np
from collect import read, qualify


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study')
    cli.add_argument('episode')
    args = cli.parse_args()
    from pathlib import Path
    study, episode = Path(args.study), Path(args.episode)
    plan = read(study/'protocol.json')
    receipt = read(episode/'qualification.json')
    with np.load(episode/'episode.npz') as e, np.load(episode/'trace.npz') as t:
        trace = {k:t[k].copy() for k in t.files}
        actions, prior = e['controller_action'], e['prior']
    def assess(values, peaks=prior):
        return qualify(values, peaks, receipt['checks'], plan['criteria'], actions, 1/plan['physics_hz'])
    assert assess(trace)['accepted']
    tests = 1
    for field, index, value, gate in (
        ('neighbor_displacement_m', (30, 0), .00101, 'neighbors_preserved'),
        ('neighbor_rotation_deg', (30, 1), 1.01, 'neighbors_preserved'),
        ('centering_error_m', (-1, 0), .0021, 'centered'),
        ('speed_m_s', -1, .0051, 'quiet'),
        ('angular_speed_rad_s', -1, .088, 'quiet'),
        ('robot_target', -1, True, 'released'),
        ('table_target', -1, False, 'table_supported'),
        ('pad_contacts', (1, slice(None)), False, 'controlled_until_release')):
        changed = {k:v.copy() for k,v in trace.items()}
        changed[field][index] = value
        result = assess(changed)
        assert not result['accepted'] and not result['gates'][gate], gate
        tests += 1
    peaks = prior.copy()
    peaks[0, 0] = .00101
    assert not assess(trace, peaks)['accepted']
    tests += 1
    for field, replacement in (('t', trace['t'][:-1]), ('speed_m_s', np.full_like(trace['speed_m_s'], np.nan))):
        invalid = dict(trace)
        invalid[field] = replacement
        try:
            assess(invalid)
        except ValueError:
            tests += 1
        else:
            raise AssertionError('Corrupt trace accepted')
    print(f'{tests} qualification checks passed')


if __name__ == '__main__':
    main()
