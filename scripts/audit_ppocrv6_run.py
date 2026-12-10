"""Independently verify a saved PP-OCRv6 run. Standard library only; no GPU required."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def normalized(text):
    if not isinstance(text, str):
        raise TypeError('Expected Unicode text')
    return ''.join(c for c in text if not c.isspace())


def edit_distance(a, b):
    """Exact unit-cost Levenshtein, using an independent bit-vector algorithm."""
    if not a:
        return len(b)
    masks = {}
    for i, char in enumerate(a):
        masks[char] = masks.get(char, 0) | (1 << i)
    positive, negative = (1 << len(a)) - 1, 0
    score, high = len(a), 1 << (len(a) - 1)
    for char in b:
        equal = masks.get(char, 0)
        xv = equal | negative
        xh = (((equal & positive) + positive) ^ positive) | equal
        ph = negative | ~(xh | positive)
        mh = positive & xh
        score += bool(ph & high) - bool(mh & high)
        ph = (ph << 1) | 1
        mh <<= 1
        positive = mh | ~(xv | ph)
        negative = ph & xv
    return score


def ground_truth(path):
    texts = []
    for lineno, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            prefix, text = line.rsplit(',', 1)
            coordinates = prefix.split(',')
            if len(coordinates) < 8 or len(coordinates) % 2:
                raise ValueError('Invalid polygon')
            if not all(math.isfinite(float(x)) for x in coordinates):
                raise ValueError('Non-finite coordinate')
        except ValueError as exc:
            raise ValueError(f'{path}:{lineno}: invalid polygon...,text label') from exc
        texts.append(text)
    return '\n'.join(texts)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def read_ids(path):
    ids = [x.strip() for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f'Empty/duplicate IDs: {path}')
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    run, data = Path(args.run_dir), Path(args.data_root)
    out = Path(args.out) if args.out else run / '05_independent_audit'
    if out.resolve() in {run.resolve(), (run / '04_results').resolve()}:
        raise ValueError('Choose a separate audit output directory')
    meta = read_json(run / 'run_metadata.json')
    split = meta['split']
    ids = read_ids(run / '01_data/evaluation_ids.txt')
    official = read_ids(data / f'split_{split}.txt')
    if set(ids) != set(official) or len(ids) != 1000:
        raise ValueError('Run must contain the exact official 1000-page split')
    records = read_jsonl(run / '03_predictions/ppocrv6_baseline.jsonl')
    if len(records) != len(ids) or len({x['page_id'] for x in records}) != len(ids):
        raise ValueError('Missing/duplicate predictions')
    lookup = {x['page_id']: x for x in records}
    if set(lookup) != set(ids):
        raise ValueError('Prediction IDs differ from selected IDs')
    previous = read_json(run / '04_results/summary.json')
    old = {x['page_id']: x for x in csv.DictReader((run / '04_results/per_page.csv').open(encoding='utf-8-sig'))}
    comparisons_path = run / '04_results/page_text_comparison.jsonl'
    comparisons = {x['page_id']: x for x in read_jsonl(comparisons_path)} if comparisons_path.exists() else None
    rows, issues = [], []
    for pid in ids:
        rec = lookup[pid]
        if rec.get('run_id') != meta['run_id']:
            raise ValueError(f'Run identity mismatch: {pid}')
        if rec.get('status') not in {'ok', 'error'}:
            raise ValueError(f'Unknown status: {pid}')
        if rec['status'] == 'error' and rec['text'] != '':
            raise ValueError(f'Error record must contain an empty prediction: {pid}')
        raw_gt = ground_truth(data / 'M5HisDoc_regular/label_textline' / f'{pid}.txt')
        gt, pred = normalized(raw_gt), normalized(rec['text'])
        if not gt:
            raise ValueError(f'Empty GT: {pid}')
        distance = edit_distance(gt, pred)
        ar = 100 * (1 - distance / len(gt))
        reported = old.get(pid)
        table_matches = bool(reported) and int(reported['N']) == len(gt) and math.isclose(float(reported['AR']), ar, abs_tol=1e-9)
        if reported:
            table_matches = table_matches and sum(int(reported[k]) for k in ('S', 'D', 'I')) == distance
            table_matches = table_matches and len(pred) == len(gt) - int(reported['D']) + int(reported['I'])
        gt_matches = None if comparisons is None else comparisons.get(pid, {}).get('gt') == raw_gt
        pred_matches = None if comparisons is None else comparisons.get(pid, {}).get('prediction') == rec['text']
        raw_join_matches = None
        if rec['status'] == 'ok' and isinstance(rec.get('ocr', {}).get('rec_texts'), list):
            raw_join_matches = '\n'.join(rec['ocr']['rec_texts']) == rec['text']
        if not table_matches or gt_matches is False or pred_matches is False or raw_join_matches is False:
            issues.append(pid)
        rows.append({'page_id': pid, 'N': len(gt), 'pred_chars': len(pred), 'edit_distance': distance,
                     'independent_AR': ar, 'saved_table_matches': table_matches,
                     'saved_GT_matches': gt_matches, 'saved_prediction_matches': pred_matches,
                     'raw_rec_text_join_matches': raw_join_matches, 'status': rec['status']})
    macro = sum(x['independent_AR'] for x in rows) / len(rows)
    micro = 100 * (1 - sum(x['edit_distance'] for x in rows) / sum(x['N'] for x in rows))
    macro_matches = math.isclose(macro, previous['AR_macro_percent'], abs_tol=1e-9)
    micro_matches = math.isclose(micro, previous['AR_micro_percent_diagnostic_only'], abs_tol=1e-9)
    config = meta.get('identity', {}).get('config', {})
    summary = {'source_run_id': meta['run_id'], 'split': split, 'pages': len(rows),
               'independent_AR_macro_percent': macro, 'independent_AR_micro_percent': micro,
               'saved_macro_matches': macro_matches, 'saved_micro_matches': micro_matches,
               'negative_AR_pages': sum(x['independent_AR'] < 0 for x in rows),
               'empty_predictions': sum(x['pred_chars'] == 0 for x in rows),
               'runtime_error_pages': sum(x['status'] == 'error' for x in rows),
               'page_mismatches': issues, 'reported_config': config,
               'all_scoring_checks_passed': not issues and macro_matches and micro_matches,
               'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'scope': 'Checks saved texts, IDs, GT parsing, and edit distance; does not rerun OCR or infer model quality.'}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'audit_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (out / 'audit_pages.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k: v for k, v in summary.items() if k != 'reported_config'}, ensure_ascii=False, indent=2))
    print('Audit output:', out)
    if not summary['all_scoring_checks_passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
