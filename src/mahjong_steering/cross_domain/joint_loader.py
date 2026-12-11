"""Masked E/GCP data bridge. Reads labels, never derives them from physics.

The exact Windows BranchDataset supplies the base tensors. This wrapper adds
causal input masks, explicit label domains and loss masks. No model is trained.
Do not send ``labels`` or ``metadata`` to an observation encoder.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from critic_fit import BranchDataset, receipt
from critic_head import CriticConfig


PREDICATES = ('keep_upright', 'keep_in_place', 'keep_order', 'return_to_place', 'keep_completed_state')
CONFIG = CriticConfig(goal_dim=10, object_feature_dim=2)
INPUT_EXTRAS = ('goal_valid', 'object_visible', 'target_object_mask', 'target_object_valid', 'allowed_move', 'allowed_move_known',
                'vlm_contact_xy', 'vlm_contact_valid', 'vlm_direction_xy', 'vlm_direction_valid',
                'vlm_view', 'target_parameters', 'target_parameters_valid', 'predicate_active')


def relative_file(parent, value):
    relative = Path(value)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Archive path must stay inside its manifest directory')
    path = (parent / relative).resolve()
    if parent.resolve() not in path.parents:
        raise ValueError('Archive escapes its manifest directory')
    return path


def tensor(array):
    result = torch.from_numpy(np.array(array, copy=True))
    return result.float() if result.is_floating_point() else result


def e_extras(x, y):
    """Existing E annotation semantics only; no new work-order labels."""
    n = x['object_valid'].shape[1]
    active = x['active_mask'][0].numpy()
    visible = x['object_features'][0].numpy().astype(bool)
    event = np.zeros((4, n, 5), bool)
    event[:, :, 0] = y['violation'][0].numpy()
    known = np.zeros_like(event)
    known[:, :, 0] = True
    predicate_active = np.zeros((n, 5), bool)
    predicate_active[:, 0] = active
    progress = y['progress'][0].numpy()
    valid = y['progress_valid'][0].numpy()
    useful = y['useful'][0].numpy()
    return dict(goal_valid=np.ones(10, bool), object_visible=visible,
                target_object_mask=x['roles'][0, :, 2].numpy().astype(bool),
                target_object_valid=np.array(bool(x['roles'][0, :, 2].any())),
                allowed_move=np.zeros(n, bool), allowed_move_known=np.array(False),
                vlm_contact_xy=np.zeros(2, np.float32), vlm_contact_valid=np.array(False),
                vlm_direction_xy=np.zeros(2, np.float32), vlm_direction_valid=np.array(False),
                vlm_view=np.zeros(2, np.float32), target_parameters=np.array([.032, 0.], np.float32),
                target_parameters_valid=np.array([True, False]),
                predicate_active=predicate_active, predicate_event=event, predicate_known=known,
                progress_native=progress, progress_native_valid=valid,
                progress_2s=progress, progress_2s_valid=valid,
                progress_first=np.zeros(4, np.float32), progress_first_valid=np.zeros(4, bool),
                useful_native=useful, useful_native_valid=np.ones(4, bool),
                useful_2s=useful, useful_2s_valid=np.ones(4, bool),
                useful_first=np.zeros(4, bool), useful_first_valid=np.zeros(4, bool),
                stage_completed=np.zeros(4, bool), stage_completed_known=np.zeros(4, bool),
                stage_completion_lost=np.zeros(4, bool), stage_completion_lost_known=np.zeros(4, bool),
                stage_completion_s=np.zeros(4, np.float32), stage_completion_s_valid=np.zeros(4, bool),
                other_protection_known=np.zeros(4, bool))


class JointBranchDataset:
    def __init__(self, manifests, split, progress_view='native', max_objects=5, entry_filter='all',
                 asset_version=None, source_start=None):
        if split not in ('train', 'validation', 'development'):
            raise ValueError('This delivery loader does not open sealed test data')
        if progress_view not in ('native', '2s', 'first'):
            raise ValueError('Choose native, 2s or first without conflating endpoints')
        if entry_filter not in ('all', 'released_compact', 'compact_release_unconfirmed'):
            raise ValueError('Unknown stage-entry evidence filter')
        self.progress_view, self.max_objects = progress_view, max_objects
        self.entries = []
        seen = set()
        for path in manifests:
            dataset = BranchDataset(path, CONFIG)
            m = dataset.metadata
            if m['split'] != split:
                raise ValueError('A development/validation manifest cannot enter a train dataset')
            if m.get('joint_schema') == 'multistage_masked_joint_v1':
                domain = 'gcp_multistage_gap46mm'
            elif m.get('label_version') == 'E-v1-native-2s-stage-error-reduction-and-active-fall':
                domain = 'windows_E_gap32mm'
            else:
                raise ValueError('Unrecognized label domain; add an explicit adapter instead of guessing')
            for i, r in enumerate(dataset.records):
                if asset_version is not None and r.get('asset_version') != asset_version:
                    continue
                if source_start is not None and r.get('source_start') != source_start:
                    continue
                if entry_filter != 'all' and not r.get('entry_filters', {}).get(entry_filter, False):
                    continue
                identity = (domain, r['root_id'])
                if identity in seen:
                    raise ValueError('Duplicate root across manifests')
                if r.get('source_kind') != 'natural_policy':
                    raise ValueError('Only natural candidates belong to this joint pool')
                seen.add(identity)
                self.entries.append((dataset, i, domain))
        self.family_counts = Counter((d, data.records[i]['family_id']) for data, i, d in self.entries)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        dataset, i, domain = self.entries[index]
        record = dataset.records[i]
        x, original = dataset[i]
        n = len(record['object_ids'])
        if n > self.max_objects:
            raise ValueError('Increase max_objects explicitly for this scene')
        if domain == 'gcp_multistage_gap46mm':
            path = relative_file(dataset.path.parent, record['joint_archive'])
            if receipt(path) != record['joint_archive_receipt']:
                raise ValueError('Sidecar receipt differs')
            with np.load(path, allow_pickle=False) as z:
                extra = {key: z[key] for key in z.files}
        else:
            extra = e_extras(x, original)
        # Missing image tokens are zeroed explicitly, independent of protection.
        # The delivered base archive itself remains byte-for-byte unchanged.
        x['object_rgb'] = x['object_rgb'] * tensor(extra['object_visible'])[None, :, :, :, None, None, None]
        x['goal'] = x['goal'] * tensor(extra['goal_valid'])[None]
        observation = {key: tensor(extra[key]).unsqueeze(0) for key in INPUT_EXTRAS}
        observation['domain_onehot'] = torch.tensor([[domain == 'windows_E_gap32mm', domain == 'gcp_multistage_gap46mm']], dtype=torch.float32)
        # Only the declaration of an active condition is observable; its outcome
        # and previous physical fall latch remain labels/evidence below.
        view = self.progress_view
        event, known = tensor(extra['predicate_event'])[None], tensor(extra['predicate_known'])[None]
        active = observation['predicate_active'][:, None]
        labels = dict(progress=tensor(extra['progress_' + view])[None],
                      progress_valid=tensor(extra['progress_' + view + '_valid'])[None],
                      useful=tensor(extra['useful_' + view])[None],
                      useful_valid=tensor(extra['useful_' + view + '_valid'])[None],
                      violation=event[:, :, :, 0], violation_known=known[:, :, :, 0],
                      predicate_event=event, predicate_known=known,
                      stage_completed=tensor(extra['stage_completed'])[None],
                      stage_completed_known=tensor(extra['stage_completed_known'])[None],
                      stage_completion_lost=tensor(extra['stage_completion_lost'])[None],
                      stage_completion_lost_known=tensor(extra['stage_completion_lost_known'])[None],
                      stage_completion_s=tensor(extra['stage_completion_s'])[None],
                      stage_completion_s_valid=tensor(extra['stage_completion_s_valid'])[None])
        labels['any_registered_violation'] = (event & known & active).any((-1, -2))
        labels['any_registered_violation_known'] = labels['any_registered_violation'] | ((~active | known).all((-1, -2)))
        labels['whole_workorder_known'] = torch.zeros((1, 4), dtype=torch.bool)
        labels['upright_loss_mask'] = known[:, :, :, 0] & x['active_mask'][:, None]
        self._pad(x, observation, labels, n)
        family = (domain, record['family_id'])
        return dict(inputs=x, observation=observation, labels=labels,
                    family_weight=torch.tensor([1. / (len(self.family_counts) * self.family_counts[family])]),
                    metadata=dict(root_id=record['root_id'], family_id=record['family_id'], split=dataset.metadata['split'],
                        label_domain=domain, label_version=record.get('label_version', dataset.metadata['label_version']),
                        stage=record.get('stage'), progress_view=view, object_ids=record['object_ids'],
                        asset_version=record.get('asset_version', 'native-B-six-faces'),
                        source_start=record.get('source_start', 'E_archive_declared_rollin'),
                        source_policy=record.get('source_policy'), candidate_policy=record.get('candidate_policy'),
                        source_episode=record.get('source_episode', record.get('episode_id')),
                        candidate_seeds=record['candidate_seeds'], source_kind=record['source_kind'],
                        policy_prompt=record.get('policy_prompt', ''),
                        native_progress_endpoint=record.get('native_progress_endpoint', '2s'),
                        entry_class=record.get('entry_class', 'not_supplied'),
                        stage_entry_evidence=record.get('stage_entry_evidence'),
                        entry_filters=record.get('entry_filters', {}),
                        original_manifest=str(dataset.path)))

    def _pad(self, x, observation, labels, n):
        count = self.max_objects - n
        if not count:
            return
        def pad(mapping, key, axis):
            value = mapping[key]
            shape = list(value.shape)
            shape[axis] = count
            mapping[key] = torch.cat([value, torch.zeros(shape, dtype=value.dtype)], dim=axis)
        for key, axis in {'object_rgb': 2, 'object_features': 2, 'roles': 1, 'object_valid': 1, 'active_mask': 1}.items():
            pad(x, key, axis)
        for key, axis in {'object_visible': 2, 'target_object_mask': 1, 'allowed_move': 1, 'predicate_active': 1}.items():
            pad(observation, key, axis)
        for key in ('violation', 'violation_known', 'predicate_event', 'predicate_known', 'upright_loss_mask'):
            pad(labels, key, 2)


def collate(rows):
    if not rows:
        raise ValueError('No complete roots')
    result = {group: {key: torch.cat([row[group][key] for row in rows]) for key in rows[0][group]}
              for group in ('inputs', 'observation', 'labels')}
    result['family_weight'] = torch.cat([row['family_weight'] for row in rows])
    result['metadata'] = [row['metadata'] for row in rows]
    return result


def masked_loss(prediction, batch, beta):
    """Known-label loss bridge, not a trainer or a change to old fitted weights.

    Existing per-object logits supervise the measured upright event only. A
    future predicate head may provide predicate_logits[B,K,O,5]; unknown cells
    are excluded. Progress stays meters in its explicitly conditioned domain.
    """
    labels, obs = batch['labels'], batch['observation']
    valid = labels['progress_valid']
    mse = ((prediction['progress'] - labels['progress']).square() * valid).sum(1) / valid.sum(1).clamp_min(1)
    if 'predicate_logits' in prediction:
        target = labels['predicate_event']
        mask = labels['predicate_known'] & obs['predicate_active'][:, None]
        bce = F.binary_cross_entropy_with_logits(prediction['predicate_logits'], target.float(), reduction='none')
        risk = (bce * mask).sum((-1, -2)).mean(1)
    else:
        bce = F.binary_cross_entropy_with_logits(prediction['violation_logits'], labels['violation'].float(), reduction='none')
        risk = (bce * labels['upright_loss_mask']).sum(-1).mean(1)
    terms = mse + float(beta) * risk
    weights = batch['family_weight'].to(terms)
    return dict(loss=(terms * weights).sum() / weights.sum(), root_mse=mse, root_bce=risk)
