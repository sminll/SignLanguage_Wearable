"""Reproduce the existing gravity preprocessing for subject3, on pinned raw data."""
import hashlib
import importlib.util
import io
import json
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
SOURCE_COMMIT = 'b041d2506fe339dd12f44ab29428e3e4d56bed6d'
LABELS = {'아프다', '교통사고'}
CODE = ROOT / 'preprocessing' / 'sign_gravity_model.py'
spec = importlib.util.spec_from_file_location('sign_gravity_model', CODE)
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)
scaler = json.loads((ROOT / 'preprocessing' / 'app_scaler.json').read_text(encoding='utf-8-sig'))
mean, scale = np.asarray(scaler['mean']), np.asarray(scaler['scale'])
assert mean.shape == scale.shape == (532,) and np.all(scale > 0)
processed = OUT / 'sensor-data' / 'processed'
processed.mkdir(parents=True, exist_ok=False)
manifest, features, quality, rejected = [], [], [], []
seen_identities, seen_hashes = set(), set()

p = subprocess.Popen(['git', '-C', str(ROOT), 'archive', SOURCE_COMMIT, 'sensor-data/training'], stdout=subprocess.PIPE)
try:
    with tarfile.open(fileobj=p.stdout, mode='r|') as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith('.csv'):
                continue
            blob = tar.extractfile(member).read()
            if not any(label.encode('utf-8') in blob for label in LABELS):
                continue
            frame = pd.read_csv(io.BytesIO(blob), keep_default_na=False)
            if frame.empty or 'label' not in frame or 'subject_id' not in frame:
                continue
            label = model.canonical(frame.label.iloc[0])
            if label not in LABELS or model.normalize_person(frame.subject_id.iloc[0]) != 'subject3':
                continue
            sha = hashlib.sha256(blob).hexdigest()
            try:
                meta, hands = model.read_trial(blob)
                vector = model.trial_features(hands)
                identity = (meta['person'], meta['session'], meta['trial_id'])
                if identity in seen_identities or sha in seen_hashes:
                    raise ValueError('duplicate_trial_identity_or_sha256')
                seen_identities.add(identity)
                seen_hashes.add(sha)
                # Exactly the gravity reference used in hand_features; FSR and all metadata remain untouched.
                cleaned = frame.drop_duplicates(['hand', 'sample_seq'], keep='first').copy()
                for name, values in zip(('left', 'right'), hands):
                    a, w = values[:, :3], values[:, 3:]
                    gm = np.linalg.norm(w, axis=1)
                    gravity = a[gm <= np.percentile(gm, 30)].mean(axis=0)
                    rotation = model.rotation_to_up(gravity)
                    mask = frame.hand.eq(name)
                    raw_imu = frame.loc[mask, ['ax','ay','az','gx','gy','gz']].to_numpy(float)
                    frame.loc[mask, ['ax','ay','az']] = raw_imu[:, :3] @ rotation.T
                    frame.loc[mask, ['gx','gy','gz']] = raw_imu[:, 3:] @ rotation.T
                    hand_rows = cleaned[cleaned.hand.eq(name)].copy()
                    times = np.sort(pd.to_numeric(hand_rows.time_ms).to_numpy(float))
                    quality.append(dict(source_path=member.name, hand=name, samples=len(times),
                        span_ms=float(times[-1]-times[0]), max_gap_ms=float(np.diff(times).max()),
                        invalid_imu_fraction=float(np.mean(pd.to_numeric(hand_rows.imu_ok, errors='coerce').to_numpy(float) != 1)),
                        gravity_x=float(gravity[0]), gravity_y=float(gravity[1]), gravity_z=float(gravity[2])))
                frame['processing_version'] = 'gravity_frame_v1'
                frame['raw_source_sha256'] = sha
                dest = processed / Path(member.name).parent.name / Path(member.name).name
                dest.parent.mkdir(parents=True, exist_ok=True)
                frame.to_csv(dest, index=False, encoding='utf-8-sig', float_format='%.17g')
                row = dict(source_path=member.name, source_sha256=sha, person=meta['person'],
                           session=meta['session'], trial_id=meta['trial_id'], canonical_sign=label, date=meta['date'])
                manifest.append(row)
                features.append({**row, **{f'f{i:03d}': float(value) for i, value in enumerate(vector)}})
            except (model.SkipTrial, ValueError, KeyError, TypeError) as exc:
                rejected.append(dict(source_path=member.name, source_sha256=sha, reason=str(exc)))
finally:
    p.stdout.close()
    if p.wait() != 0:
        raise RuntimeError('Failed to read pinned Git archive')
if not features:
    raise RuntimeError('No eligible records')
counts = Counter(row['canonical_sign'] for row in manifest)
if set(counts) != LABELS:
    raise RuntimeError('Missing at least one requested label: ' + repr(counts))
names = [f'f{i:03d}' for i in range(532)]
f = pd.DataFrame(features)
assert np.isfinite(f[names].to_numpy(float)).all()
(OUT/'features').mkdir()
f.to_csv(OUT/'features'/'gravity_features.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
standard = f.copy()
standard.loc[:, names] = (f[names].to_numpy(float) - mean) / scale
standard.to_csv(OUT/'features'/'app_standardized_features.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
pd.DataFrame(manifest).to_csv(OUT/'data_manifest.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(quality).to_csv(OUT/'quality_checks.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
info = dict(source_branch='training-data-raw', source_commit=SOURCE_COMMIT, person='subject3',
            signs=sorted(LABELS), counts=dict(counts), processed_trials=len(manifest), rejected=rejected,
            feature_count=532, feature_code_sha256=hashlib.sha256(CODE.read_bytes()).hexdigest(),
            app_scaler_fit_scope=scaler['fit_scope'], accuracy_measured=False)
(OUT/'snapshot_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps(info, ensure_ascii=False, indent=2))
