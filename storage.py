import csv
import html
import json
import os
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path


def data_home():
    base = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / '.local/share')))
    root = base / 'SmokingMonitor'
    root.mkdir(parents=True, exist_ok=True)
    return root


DEFAULTS = {'camera': 0, 'record_video': False, 'retention_hours': 24,
            'storage_mb': 1024, 'threshold': .75, 'joint_camera': -1}


def load_settings(root):
    try:
        obj = json.loads((root / 'settings.json').read_text('utf-8'))
        return {**DEFAULTS, **{k: obj[k] for k in DEFAULTS if k in obj}}
    except (OSError, ValueError, TypeError):
        return DEFAULTS.copy()


def save_settings(root, obj):
    tmp = root / 'settings.tmp'
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(root / 'settings.json')


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.db = sqlite3.connect(self.root / 'history.sqlite3', timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY, start REAL, end REAL, puffs INTEGER,
            score REAL, mode TEXT, status TEXT);
          CREATE TABLE IF NOT EXISTS coverage (
            id INTEGER PRIMARY KEY, start REAL, end REAL);
        ''')
        self.db.commit()
        from joints import schema
        schema(self.db)

    def recover(self):
        self.db.execute("UPDATE sessions SET status='interrupted' WHERE status='active'")
        self.db.commit()

    def save_session(self, session, status):
        values = (session.start, session.last, session.puffs, session.score,
                  session.mode, status)
        if session.db_id is None:
            session.db_id = self.db.execute(
                'INSERT INTO sessions(start,end,puffs,score,mode,status) VALUES(?,?,?,?,?,?)',
                values).lastrowid
        else:
            self.db.execute('UPDATE sessions SET start=?,end=?,puffs=?,score=?,mode=?,status=? WHERE id=?',
                            values + (session.db_id,))
        self.db.commit()

    def begin_coverage(self, now):
        ident = self.db.execute('INSERT INTO coverage(start,end) VALUES(?,?)', (now, now)).lastrowid
        self.db.commit()
        return ident

    def heartbeat(self, ident, now):
        self.db.execute('UPDATE coverage SET end=? WHERE id=?', (now, ident))
        self.db.commit()

    def rows(self):
        return [dict(r) for r in self.db.execute('SELECT * FROM sessions ORDER BY start DESC')]

    def coverage(self):
        return [dict(r) for r in self.db.execute('SELECT * FROM coverage')]

    def clear(self):
        self.db.execute('DELETE FROM joint_links')
        self.db.execute('DELETE FROM sessions')
        self.db.execute('DELETE FROM coverage')
        self.db.commit()
        self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        self.db.execute('VACUUM')

    def close(self):
        self.db.close()


def bounds(days=1, offset=0, now=None):
    # Naive local midnights are each converted with the OS timezone rules,
    # so periods spanning daylight-saving changes have the correct length.
    now = now or datetime.now()
    end = datetime.combine(now.date() + timedelta(days=1-offset), datetime.min.time())
    start = end - timedelta(days=days)
    return start.timestamp(), end.timestamp()


def metrics(rows, coverage, start, end):
    rows = [r for r in rows if start <= r['start'] < end]
    hours = sum(max(0, min(c['end'], end)-max(c['start'], start)) for c in coverage)/3600
    calibrated = sum(r['mode'] == 'calibrated' for r in rows)
    return {'sessions': len(rows), 'possible': len(rows)-calibrated,
            'calibrated': calibrated, 'estimated_cigarettes': calibrated,
            'hours': hours, 'rate': calibrated/hours if hours else None,
            'minutes': sum(max(0, min(r['end'], end)-max(r['start'], start)) for r in rows)/60}


def insights(rows, coverage, days):
    current = metrics(rows, coverage, *bounds(days))
    previous = metrics(rows, coverage, *bounds(days, days))
    notes = [f"Observed time: {current['hours']:.1f} hours. Time outside the camera view is unknown."]
    if current['calibrated'] < 3 or current['hours'] < 1:
        notes.append('Collect more calibrated observations before interpreting patterns.')
    else:
        start, end = bounds(days)
        buckets = [0]*24
        for r in rows:
            if r['mode'] == 'calibrated' and start <= r['start'] < end:
                buckets[datetime.fromtimestamp(r['start']).hour] += 1
        peak = max(range(24), key=buckets.__getitem__)
        notes.append(f'Most logged calibrated sessions started around {peak:02}:00–{(peak+1)%24:02}:00. '
                     'Try planning a short alternative activity before that time; camera coverage can bias this pattern.')
    if current['hours'] >= 1 and previous['hours'] >= 1 and current['calibrated'] >= 3 and previous['calibrated'] >= 3:
        notes.append(f"Calibrated sessions per observed hour: {current['rate']:.2f}; previous equal-length period: {previous['rate']:.2f}.")
    else:
        notes.append('A comparison requires at least one observed hour and three calibrated sessions in both periods.')
    return notes


def export_csv(store, target):
    with open(target, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['id','start_local','last_detected_gesture_local','observed_duration_seconds',
                         'detected_gestures','model_score_not_accuracy','mode','status','estimated_cigarettes'])
        for r in store.rows():
            writer.writerow([r['id'], datetime.fromtimestamp(r['start']).astimezone().isoformat(),
                             datetime.fromtimestamp(r['end']).astimezone().isoformat(),
                             round(r['end']-r['start'],1),r['puffs'],round(r['score'],3),r['mode'],r['status'],
                             'unknown'])


def export_report(store, target, days):
    rows, coverage = store.rows(), store.coverage()
    m = metrics(rows, coverage, *bounds(days))
    from joints import JointBook
    joint_counts=JointBook(store.db).summary(*bounds(days))
    notes = ''.join('<li>'+html.escape(n)+'</li>' for n in insights(rows, coverage, days))
    trs = ''
    start, end = bounds(days)
    for r in rows:
        if start <= r['start'] < end:
            vals = [datetime.fromtimestamp(r['start']).astimezone().strftime('%Y-%m-%d %H:%M:%S %z'),
                    f"{(r['end']-r['start'])/60:.1f}", str(r['puffs']), r['mode'], r['status']]
            trs += '<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in vals)+'</tr>'
    content = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Smoking Monitor report</title>
    <style>body{{font:16px system-ui;max-width:1000px;margin:40px auto;padding:20px;color:#18323c}}h1{{color:#12716a}}
    table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #ddd}}
    .stats{{padding:22px;background:#edf7f4;border-radius:12px;line-height:2}}</style>
    <h1>Smoking Monitor · Experimental report</h1><p>Rolling {days} calendar day(s), including today. Generated {datetime.now().astimezone().isoformat(timespec='seconds')}.</p>
    <div class="stats">Possible sessions: {m['possible']} · Calibrated sessions: {m['calibrated']}<br>
    Unique cigarettes/joints: unknown in this session report · Observed camera time: {m['hours']:.1f} hours<br>
    Observed session duration: {m['minutes']:.1f} minutes</div>
    <p>*Use the Joint tracking export for persistent object IDs and association methods. Repeated gestures do not prove smoking. Session boundaries and cigarette counts are estimates. No inference is made about unobserved time.</p>
    <p>Unique linked joint IDs used: {joint_counts[1]} (user-confirmed {joint_counts[0]}, others inferred). Unassigned sessions: {joint_counts[2]}. Marked finished: {joint_counts[3]}. These are tracked IDs and may be incomplete.</p><ul>{notes}</ul><table><tr><th>Session start</th><th>Minutes</th><th>Gestures</th><th>Mode</th><th>End reason</th></tr>{trs}</table>
    <p>Data is processed locally. This report contains personal behavioral information.</p></html>'''
    Path(target).write_text(content, encoding='utf-8')
