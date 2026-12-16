"""Extract XIAO recordings and create explicitly synthetic missing-hand rows."""
import csv
import hashlib
import io
import json
import re
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE_COMMIT = 'b041d2506fe339dd12f44ab29428e3e4d56bed6d'
LABELS = {'교통사고': 'traffic', '머리': 'head', '아프다': 'pain'}
SENSORS = [f'fsr{i}' for i in range(1, 7)] + ['ax', 'ay', 'az', 'gx', 'gy', 'gz']

def digest(data):
    return hashlib.sha256(data).hexdigest()

def encode_csv(fields, rows):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode('utf-8-sig')

def normalize_person(value):
    matched = re.fullmatch(r'subject-?(\d+)', value.strip(), re.I)
    return 'subject' + str(int(matched.group(1))) if matched else value.strip()

if (ROOT/'sensor-data').exists() or (ROOT/'data_manifest.csv').exists():
    raise SystemExit('Output exists. Run only in a new empty output directory.')
records = []
seen = set()
process = subprocess.Popen(['git','-C',str(ROOT),'archive',SOURCE_COMMIT,'sensor-data/training','sensor-data/measurements'],stdout=subprocess.PIPE)
with tarfile.open(fileobj=process.stdout,mode='r|') as archive:
    for item in archive:
        if not item.isfile() or not item.name.endswith('.csv'):
            continue
        app = item.name.startswith('sensor-data/training/')
        legacy = item.name.startswith('sensor-data/measurements/') and '/XIAO/' in item.name
        if not (app or legacy):
            continue
        blob = archive.extractfile(item).read()
        if not any(label.encode('utf-8') in blob for label in LABELS):
            continue
        reader = csv.DictReader(io.StringIO(blob.decode('utf-8-sig'),newline=''))
        fields = reader.fieldnames
        if not fields or not {'subject_id','session_id','trial_id','label','source','hand',*SENSORS}.issubset(fields):
            continue
        groups = {}
        allrows = list(reader)
        for row in allrows:
            if row['label'] not in LABELS or row['source'] != 'REAL':
                continue
            if app and (row.get('board_type') != 'XIAO' or row.get('record_kind') != 'training'):
                continue
            key = (row['label'],normalize_person(row['subject_id']),row['session_id'],row['trial_id'])
            if not all(key) or row['hand'] not in {'left','right'}:
                raise ValueError('Invalid identity or hand in '+item.name)
            groups.setdefault(key,[]).append(row)
        for (label,person,session,trial), rows in groups.items():
            identity = (person,session,trial,label)
            if identity in seen:
                raise ValueError('Duplicate trial identity: '+repr(identity))
            seen.add(identity)
            hands = {r['hand'] for r in rows}
            sample_key = digest((item.name+'\0'+session+'\0'+trial+'\0'+label).encode())[:24]
            basename = sample_key+'.csv'
            raw_path = ROOT/'sensor-data'/'raw'/LABELS[label]/basename
            paired_path = ROOT/'sensor-data'/'two_hand'/LABELS[label]/basename
            raw_path.parent.mkdir(parents=True,exist_ok=True)
            paired_path.parent.mkdir(parents=True,exist_ok=True)
            # A complete single-trial app file is copied byte-for-byte. Legacy files
            # may also contain rest rows, so only target trial rows are extracted.
            direct_copy = len(groups)==1 and len(rows)==len(allrows)
            raw_blob = blob if direct_copy else encode_csv(fields,rows)
            raw_path.write_bytes(raw_blob)
            copied = [{**row,'synthetic_hand':'false'} for row in rows]
            missing = sorted({'left','right'}-hands)
            if missing:
                for row in rows:
                    fake = {**row,'hand':missing[0],'synthetic_hand':'true'}
                    for sensor in SENSORS:
                        fake[sensor] = '0'
                    # A manufactured IMU status must never be treated as valid.
                    if 'imu_ok' in fake:
                        fake['imu_ok'] = '0'
                    copied.append(fake)
            paired_blob = encode_csv([*fields,'synthetic_hand'],copied)
            paired_path.write_bytes(paired_blob)
            records.append(dict(label=label,person=person,original_subject_id=rows[0]['subject_id'],session_id=session,trial_id=trial,
                source_type='app' if app else 'legacy_xiao',board_type='XIAO',source_path=item.name,
                source_sha256=digest(blob),raw_path=raw_path.relative_to(ROOT).as_posix(),raw_sha256=digest(raw_blob),
                raw_is_full_source_copy=direct_copy,actual_hands='+'.join(sorted(hands)),
                synthetic_hand=','.join(missing),two_hand_path=paired_path.relative_to(ROOT).as_posix(),
                two_hand_sha256=digest(paired_blob),real_rows=len(rows),synthetic_rows=len(copied)-len(rows)))
if process.wait()!=0:
    raise RuntimeError('Could not read source Git archive')
if not records or {x['label'] for x in records} != set(LABELS):
    raise RuntimeError('One or more required labels were not found')
records.sort(key=lambda x:(x['label'],x['person'],x['session_id'],x['trial_id']))
(ROOT/'data_manifest.csv').write_bytes(encode_csv(list(records[0]),records))
counts = Counter((r['label'],r['actual_hands'],r['synthetic_hand'] or '-') for r in records)
info = {'source_branch':'training-data-raw','source_commit':SOURCE_COMMIT,'only_XIAO':True,
        'identity_policy':'Equal numeric subject IDs treated as the same person, per user instruction.',
        'total_trials':len(records),'counts':[{'label':k[0],'actual_hands':k[1],'synthetic_hand':k[2],'trials':v} for k,v in sorted(counts.items())],
        'esp32_included':False,'preprocessing_performed':False,'synthetic_row_flag':'synthetic_hand',
        'synthetic_time_policy':'Copied from real-hand row only as a template, not an actual clock or synchronized sample.'}
(ROOT/'snapshot_info.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(info,ensure_ascii=False,indent=2))
