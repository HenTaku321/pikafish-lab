"""Authorized Xiangqi.com game export. No logins, cookies, concurrency or redirects."""
import argparse
import contextlib
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

from .paths import STATE, build, NET
from .uci import Engine, ICCS

FEN = 'rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1'
FILES = str.maketrans('abcdefghi', 'ihgfedcba')
API = 'https://api.xiangqi.com/api/master-games/'
MIN_INTERVAL = 3.0


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def connect(path):
    db = sqlite3.connect(path)
    db.executescript('''
        PRAGMA journal_mode=WAL;
        PRAGMA cache_size=-4096;
        CREATE TABLE IF NOT EXISTS tasks(
          seq INTEGER PRIMARY KEY, kind INTEGER NOT NULL, ident TEXT NOT NULL,
          page INTEGER NOT NULL, wave INTEGER NOT NULL, ordinal INTEGER NOT NULL,
          outcome TEXT, UNIQUE(kind, ident, page));
        CREATE INDEX IF NOT EXISTS todo ON tasks(wave,kind,ordinal,seq) WHERE outcome IS NULL;
        CREATE TABLE IF NOT EXISTS games(
          hash TEXT PRIMARY KEY, slug TEXT UNIQUE NOT NULL, part TEXT NOT NULL,
          result TEXT NOT NULL, moves TEXT NOT NULL, masks BLOB NOT NULL,
          source TEXT NOT NULL, stamp INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS settings(k TEXT PRIMARY KEY, v TEXT NOT NULL);
        INSERT OR IGNORE INTO tasks(kind,ident,page,wave,ordinal) VALUES(0,'',1,0,0);
    ''')
    return db


def get_setting(db, key, default=''):
    row = db.execute('SELECT v FROM settings WHERE k=?', (key,)).fetchone()
    return row[0] if row else default


def put(db, key, value):
    db.execute('INSERT OR REPLACE INTO settings VALUES(?,?)', (key, str(value)))


def game_hash(moves):
    text = ' '.join(moves)
    canonical = min(text, text.translate(FILES))
    return hashlib.sha256((FEN + ':' + canonical).encode()).hexdigest()


def split(key):
    bucket = int(key[:12], 16) % 10
    return 'train' if bucket < 8 else ('valid' if bucket == 8 else 'test')


def ingest(db, slug, data, engine):
    if data.get('slug') != slug:
        raise RuntimeError('Unexpected game identifier; stopped without advancing')
    if data.get('initial_fen') != FEN:
        return 'unsupported_start'
    moves = data.get('moves')
    if (not isinstance(moves, list) or len(moves) != data.get('move_count') or
            len(moves) > 1024 or any(not isinstance(m, str) or not ICCS.fullmatch(m) for m in moves)):
        return 'malformed'
    if len(moves) < 20:
        return 'short'
    result = data.get('result')
    if result not in ('red_win', 'black_win', 'draw'):
        return 'no_result'
    key = game_hash(moves)
    if db.execute('SELECT 1 FROM games WHERE hash=?', (key,)).fetchone():
        return 'duplicate'
    try:
        masks = engine.replay(moves)
    except ValueError:
        return 'illegal'
    if any(m not in re.findall('....', mask) for m, mask in zip(moves, masks, strict=True)):
        raise RuntimeError('Inconsistent engine mask')
    db.execute('INSERT INTO games VALUES(?,?,?,?,?,?,?,?)',
               (key, slug, split(key), result, ' '.join(moves), zlib.compress(' '.join(masks).encode(), 3),
                'Xiangqi.com', int(time.time())))
    return 'valid'


def next_task(db):
    return db.execute('''SELECT seq,kind,ident,page,wave FROM tasks WHERE outcome IS NULL
                         ORDER BY wave,kind,ordinal,seq LIMIT 1''').fetchone()


def accept(db, job, data, engine):
    seq, kind, ident, page, wave = job
    if not isinstance(data, dict):
        raise RuntimeError('Expected JSON object')
    if kind == 2:
        outcome = ingest(db, ident, data, engine)
    else:
        rows, nxt = data['items'], data['next_page_num']
        if (not isinstance(rows, list) or len(rows) > 1000 or
                (nxt is not None and (type(nxt) is not int or nxt != page + 1)) or
                bool(data.get('has_next_page', nxt is not None)) != (nxt is not None)):
            raise RuntimeError('Unexpected pagination')
        insert = 'INSERT OR IGNORE INTO tasks(kind,ident,page,wave,ordinal) VALUES(?,?,?,?,?)'
        for order, row in enumerate(rows):
            key = row['id' if kind == 0 else 'slug']
            if (kind == 0 and (type(key) is not int or key <= 0)) or (kind == 1 and
                    (not isinstance(key, str) or not re.fullmatch(r'[\w-]{1,256}', key))):
                raise RuntimeError('Unexpected identifier')
            db.execute(insert, (kind + 1, str(key), 1, wave, order))
        if nxt is not None:
            db.execute(insert, (kind, ident, nxt, wave + 1, 0))
        outcome = 'page'
    db.execute('UPDATE tasks SET outcome=? WHERE seq=?', (outcome, seq))
    return outcome


def url(job):
    _, kind, ident, page, _ = job
    if kind == 2:
        return API + 'games/' + urllib.parse.quote(ident, safe='') + '?locale=en'
    path = 'players' if kind == 0 else f'players/{int(ident)}/games'
    return API + path + f'?locale=en&page={page}'


def delay(header):
    if not header:
        return 3600
    if header.isdecimal():
        return max(60, int(header))
    try:
        return max(60, parsedate_to_datetime(header).timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        return 3600


def fetch(db, job, opener):
    for attempt in range(4):
        wait = float(get_setting(db, 'next_request', '0')) - time.time()
        if wait > 0:
            time.sleep(wait)
        with db:
            put(db, 'next_request', time.time() + MIN_INTERVAL)
        try:
            req = urllib.request.Request(url(job), headers={
                'Accept': 'application/json', 'User-Agent': 'Pikafish-Lab/1.0 (Xiangqi research)'})
            with opener.open(req, timeout=25) as response:
                if response.status != 200 or response.headers.get_content_type() != 'application/json':
                    raise RuntimeError('Unexpected response; paused')
                raw = response.read(1_048_577)
                if len(raw) > 1_048_576:
                    raise RuntimeError('Response too large; paused')
                return json.loads(raw)
        except urllib.error.HTTPError as err:
            if err.code == 404 and job[1] == 2:
                return None
            if err.code == 429 or err.headers.get('Retry-After'):
                with db:
                    put(db, 'next_request', time.time() + delay(err.headers.get('Retry-After')))
                raise SystemExit('Remote rate limit: checkpoint retained. Resume manually after cooldown.')
            if err.code not in (500, 502, 503, 504):
                raise SystemExit(f'HTTP {err.code}: access paused; no alternate credentials or hosts')
        except (TimeoutError, urllib.error.URLError, ConnectionError):
            pass
        with db:
            put(db, 'next_request', time.time() + 15 * 2 ** attempt)
    raise RuntimeError('Network unavailable. Current task kept for resume.')


def stats(db):
    return {'games': dict(db.execute('SELECT part,count(*) FROM games GROUP BY part')),
            'tasks': dict(db.execute("SELECT coalesce(outcome,'pending'),count(*) FROM tasks GROUP BY outcome"))}


def collect(binary, limit=1000, max_requests=None, path=STATE / 'corpus.sqlite3'):
    opener = urllib.request.build_opener(NoRedirect())
    with contextlib.closing(connect(path)) as db, Engine(binary, NET) as engine:
        valid = db.execute('SELECT count(*) FROM games').fetchone()[0]
        requested = 0
        print('Xiangqi.com: starting at', valid, 'target', limit or 'all')
        while (not limit or valid < limit) and (max_requests is None or requested < max_requests):
            job = next_task(db)
            if job is None:
                break
            data = fetch(db, job, opener)
            with db:
                if data is None:
                    db.execute("UPDATE tasks SET outcome='unavailable' WHERE seq=?", (job[0],))
                else:
                    valid += accept(db, job, data, engine) == 'valid'
            requested += 1
            if requested % 50 == 0:
                print('Completed requests:', requested, 'valid games:', valid)
            if requested >= 100 and not valid:
                raise RuntimeError('No valid games after 100 requests; review source schema')
        print(json.dumps(stats(db)))
        return valid


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=1000, help='total accepted games, 0 = complete export')
    parser.add_argument('--max-requests', type=int)
    parser.add_argument('--build')
    args = parser.parse_args()
    if args.limit < 0 or (args.max_requests is not None and args.max_requests <= 0):
        parser.error('Bad collection limits')
    collect(build(args.build), args.limit, args.max_requests)
