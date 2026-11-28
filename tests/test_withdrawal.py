
import numpy as np
import pytest

from withdrawal.adapter import (RIDGE, average_stats, dice_iou, frame_stats,
                                retrain, retain_update, training_system)
from withdrawal.data import build_cases
from withdrawal.evaluate import arm_indices, audit_patient, paired_win
from withdrawal.features import photo_variants


def fixture_problem():
    generator = np.random.default_rng(10)
    features = generator.normal(size=(7, 5, 4, 4)).astype(np.float32)
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[:2, :2] = 1
    return features, mask


def test_fit_and_remove_match_direct_weighted_least_squares():
    features, mask = fixture_problem()
    shifted = features.copy()
    shifted[:, 1] += 3
    training = [frame_stats(item[0], mask) for item in (features, shifted)]
    original = retrain(average_stats(training))
    reference = retrain(average_stats(training[1:]))
    channels = shifted[0].reshape(5, -1).T
    design = np.column_stack([channels[:, 1:], np.ones(mask.size)])
    target = 4*(2*mask.ravel().astype(float)-1) - channels[:,0]
    weights = np.where(mask.ravel(), 1/8, 1/24)
    expected = np.linalg.lstsq(
        np.vstack([weights[:, None]**.5 * design, RIDGE**.5 * np.eye(5)]),
        np.r_[weights**.5 * target, np.zeros(5)], rcond=None)[0]
    np.testing.assert_allclose(reference, expected)
    assert not np.allclose(original, reference)
    approx = retain_update(original, training[1], steps=5)
    gram, _ = training_system(training[1])
    distance = lambda w: (w-reference) @ gram @ (w-reference)
    assert distance(approx) < distance(original)
    assert distance(approx) > 0


def test_patient_splits_keep_all_frames_and_reject_duplicates(tmp_path):
    for patient in range(5):
        for index in range(2):
            for folder in ('Polyp', 'BinaryMask'):
                path = tmp_path / f'Patient{patient}' / folder / f'{index}.jpg'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(bytes([patient, index]))
    cases = build_cases(tmp_path, None, 42, 2, 0)
    assert cases == build_cases(tmp_path, None, 42, 2, 0)
    assert len(cases) == 10 and sum(case.audit for case in cases) == 4
    assert len({case.patient for case in cases if case.audit}) == 2
    for p in {case.patient for case in cases}:
        assert len({(case.split,case.audit) for case in cases if case.patient == p}) == 1
    path = tmp_path / 'Patient1' / 'Polyp' / '0.jpg'
    path.write_bytes(bytes([0, 0]))
    with pytest.raises(ValueError, match='two patient IDs'):
        build_cases(tmp_path, None, 42, 2, 0)


def test_query_budgets_and_no_effect_control():
    features, mask = fixture_problem()
    arms = arm_indices(4)
    assert arms == {'single_box':[0], 'varied_boxes':[0,1,2,3], 'image_augmentations':[0,4,5,6]}
    heads = {name: np.zeros(5) for name in ('original','retain_update','retrain')}
    records = audit_patient([({},features,mask)], heads, 4)
    assert len(records) == 6
    assert all(row['loss_advantage'] == 0 and row['probability_gap'] == 0 for row in records)
    np.testing.assert_array_equal(paired_win([1,0,-1]), [1,.5,0])


def test_augmentation_preserves_shape_and_mask_metrics():
    rgb = np.arange(75, dtype=np.uint8).reshape(5,5,3)
    variants = list(photo_variants(rgb))
    assert len(variants) == 3
    assert all(x.shape == rgb.shape and x.dtype == rgb.dtype for x in variants)
    assert all(np.any(x != rgb) for x in variants)
    mask = np.array([[1,1],[0,0]])
    prediction = np.array([[1,0],[1,0]])
    np.testing.assert_allclose(dice_iou(prediction,mask), (.5,1/3))


def test_evaluate_writes_paired_results_and_saved_heads(tmp_path):
    import csv
    import json

    from withdrawal.evaluate import evaluate

    cache = tmp_path/'cache'
    cache.mkdir()
    features, mask = fixture_problem()
    rows = []
    for i, (patient, split, audit) in enumerate([
        ('a','train',True), ('a','train',True), ('b','train',True),
        ('c','train',False), ('d','far_test',False), ('','kvasir_test',False)
    ]):
        name = f'{i}.npz'
        np.savez(cache/name, features=(features if audit else features[:1]) + .03*i, mask=mask)
        rows.append(dict(key=str(i), patient=patient, split=split, audit=audit, feature=name))
    (cache/'manifest.json').write_text(json.dumps(dict(settings=dict(queries=4,seed=42),cases=rows)))
    output = tmp_path/'run'
    evaluate(cache, output)
    summary = json.loads((output/'summary.json').read_text())
    assert (summary['train_patients'],summary['train_frames'],summary['withdrawal_requests']) == (3,4,2)
    with (output/'audit_per_patient.csv').open() as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == 12
    assert {int(row['frames']) for row in table if row['patient']=='a'} == {2}
    with np.load(output/'heads.npz', allow_pickle=False) as heads:
        expected = retrain(average_stats([frame_stats(features[0]+.06, mask),
                                          frame_stats(features[0]+.09, mask)]))
        np.testing.assert_allclose(heads['a_retrain'], expected)
    assert (output/'audit.png').stat().st_size > 0
    with pytest.raises(FileExistsError):
        evaluate(cache, output)
