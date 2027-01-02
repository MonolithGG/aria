"""Local Aria web chat server.

Serves the bundled Aria chat SPA (web/dist), persists chats/settings in SQLite,
switches Aria model packs by managing a local Aria OpenAI-compatible API
subprocess, and proxies streaming inference. Uses only the Python standard
library. Start it with `python aria.py web` or attach it to `serve` with
`--web` / `ARIA_WEB=1`.
"""
from pathlib import Path
import argparse, atexit, http.client, json, mimetypes, os, re, sqlite3, struct, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from thinking import decode_flags

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / 'data' / 'aria-chat.db'
FAMILIES = {0: ('gemma3', 'Gemma 3'), 1: ('qwen3_5', 'Qwen3.5'), 2: ('pascal', 'Pascal Mini')}
MODES = {4: 'q4', 8: 'q8', 12: 'mixed', 16: 'bf16'}
LABELS = {
    'gemma-3-270m': 'Gemma 3 270M',
    'gemma-3-270m-it': 'Gemma 3 270M IT',
    'qwen3.5-2b': 'Qwen3.5 2B',
    'pascal-mini-base': 'Pascal Mini Base',
}
MODEL_ORDER = {'bf16': 0, 'q8': 1, 'mixed': 2, 'q4': 3}
FAMILY_ORDER = {'gemma3': 0, 'qwen3_5': 1, 'pascal': 2}

def now_ms():
    return int(time.time() * 1000)

def detect_web_dir(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get('ARIA_WEB_DIR'):
        base = Path(os.environ['ARIA_WEB_DIR'])
        candidates += [base, base / 'dist']
    candidates += [
        ROOT / 'web' / 'dist',
        ROOT / 'web',
        ROOT / 'dist',
    ]
    for candidate in candidates:
        try:
            candidate = candidate.resolve()
        except OSError:
            continue
        if (candidate / 'index.html').is_file():
            return candidate
    return (ROOT / 'web' / 'dist').resolve()

def inspect_pack(path: Path):
    try:
        with path.open('rb') as f:
            raw = f.read(2048)
        if len(raw) != 2048:
            return None
        h = struct.unpack('<512I', raw)
        if h[6] != 0x41495241 or h[12] != 2 or h[0] not in MODES or h[10] not in FAMILIES:
            return None
        family, family_label = FAMILIES[h[10]]
        mode = MODES[h[0]]
        capacity = h[13]
        flag = h[15]
        lname = path.name.lower()
        if flag == 2:
            chat = True
        elif flag == 1:
            chat = False
        else:
            chat = (any(tag in lname for tag in ('-it', '_it', 'instruct', 'chat'))
                    or (family == 'qwen3_5' and 'base' not in lname))
        stem = path.name[:-5] if path.name.lower().endswith('.aria') else path.name
        base = re.sub(r'-(q4|q8|mixed|bf16)(?:-ctx\d+)?$', '', stem)
        model_label = LABELS.get(base, base.replace('-', ' '))
        label = f'{model_label} · {mode}'
        thinking = decode_flags(h[28], family, chat)
        return {
            'id': path.name,
            'filename': path.name,
            'path': str(path),
            'family': family,
            'family_label': family_label,
            'model': base,
            'model_label': model_label,
            'label': label,
            'mode': mode,
            'context_length': capacity,
            'chat': chat,
            'model_kind': 'chat' if chat else 'completion',
            'capabilities': ['completions'] + (['chat.completions'] if chat else []),
            'thinking': thinking,
            'size_bytes': path.stat().st_size,
            'size_mb': round(path.stat().st_size / (1024 * 1024), 1),
        }
    except OSError:
        return None

def list_models(aria_dir: Path):
    models = []
    folder = aria_dir / 'models'
    if not folder.is_dir():
        return models
    for path in sorted(folder.glob('*.aria')):
        item = inspect_pack(path)
        if item:
            models.append(item)
    models.sort(key=lambda m: (FAMILY_ORDER.get(m['family'], 9), m['model'], MODEL_ORDER.get(m['mode'], 9)))
    return models

class ChatDB:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=20)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA foreign_keys = ON')
        return conn

    def _init(self):
        with self.connect() as conn:
            conn.execute('PRAGMA journal_mode = WAL')
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    model_id TEXT,
                    model_kind TEXT,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    reasoning TEXT,
                    model_id TEXT,
                    created_at INTEGER NOT NULL,
                    meta TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, created_at);
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
            ''')

    def list_chats(self, query=None):
        sql = '''
            SELECT c.*,
              (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS message_count,
              (SELECT m.content FROM messages m WHERE m.chat_id = c.id ORDER BY m.created_at DESC, m.rowid DESC LIMIT 1) AS preview
            FROM chats c
        '''
        params = []
        if query:
            sql += " WHERE c.title LIKE ? OR EXISTS (SELECT 1 FROM messages m WHERE m.chat_id = c.id AND m.content LIKE ?)"
            like = f'%{query}%'
            params = [like, like]
        sql += ' ORDER BY c.pinned DESC, c.updated_at DESC'
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._chat_row(row) for row in rows]

    @staticmethod
    def _chat_row(row):
        return {
            'id': row['id'],
            'title': row['title'],
            'model_id': row['model_id'],
            'model_kind': row['model_kind'],
            'pinned': bool(row['pinned']),
            'created_at': row['created_at'],
            'updated_at': row['updated_at'],
            'message_count': row['message_count'] if 'message_count' in row.keys() else 0,
            'preview': (row['preview'] or '')[:240] if 'preview' in row.keys() else '',
        }

    def create_chat(self, title='New chat', model_id=None, model_kind=None):
        chat_id = 'chat-' + uuid.uuid4().hex[:16]
        ts = now_ms()
        title = (title or '').strip()[:120] or 'New chat'
        with self.connect() as conn:
            conn.execute('INSERT INTO chats(id,title,model_id,model_kind,created_at,updated_at) VALUES(?,?,?,?,?,?)',
                         (chat_id, title, model_id, model_kind, ts, ts))
        return self.get_chat(chat_id)

    def get_chat(self, chat_id):
        with self.connect() as conn:
            row = conn.execute('''SELECT c.*,
                (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS message_count,
                (SELECT m.content FROM messages m WHERE m.chat_id = c.id ORDER BY m.created_at DESC, m.rowid DESC LIMIT 1) AS preview
                FROM chats c WHERE c.id = ?''', (chat_id,)).fetchone()
            if not row:
                return None
            rows = conn.execute('SELECT * FROM messages WHERE chat_id = ? ORDER BY created_at ASC, rowid ASC', (chat_id,)).fetchall()
        chat = self._chat_row(row)
        chat['messages'] = [self._message_row(m) for m in rows]
        return chat

    @staticmethod
    def _message_row(row):
        meta = {}
        if row['meta']:
            try:
                meta = json.loads(row['meta'])
            except ValueError:
                meta = {}
        return {
            'id': row['id'],
            'chat_id': row['chat_id'],
            'role': row['role'],
            'content': row['content'],
            'reasoning': row['reasoning'],
            'model_id': row['model_id'],
            'created_at': row['created_at'],
            'meta': meta,
        }

    def update_chat(self, chat_id, fields):
        allowed = {}
        if 'title' in fields and fields['title'] is not None:
            allowed['title'] = str(fields['title']).strip()[:120] or 'New chat'
        if 'pinned' in fields:
            allowed['pinned'] = 1 if fields['pinned'] else 0
        if 'model_id' in fields:
            allowed['model_id'] = fields['model_id']
        if 'model_kind' in fields:
            allowed['model_kind'] = fields['model_kind']
        if not allowed:
            return self.get_chat(chat_id)
        allowed['updated_at'] = now_ms()
        cols = ', '.join(f'{k} = ?' for k in allowed)
        with self.connect() as conn:
            cur = conn.execute(f'UPDATE chats SET {cols} WHERE id = ?', [*allowed.values(), chat_id])
            if cur.rowcount == 0:
                return None
        return self.get_chat(chat_id)

    def delete_chat(self, chat_id):
        with self.connect() as conn:
            cur = conn.execute('DELETE FROM chats WHERE id = ?', (chat_id,))
            return cur.rowcount > 0

    def clear_chats(self):
        with self.connect() as conn:
            conn.execute('DELETE FROM chats')
            return True

    def add_message(self, chat_id, role, content, reasoning=None, model_id=None, meta=None):
        if role not in ('user', 'assistant', 'system'):
            raise ValueError('Invalid role')
        msg_id = 'msg-' + uuid.uuid4().hex[:16]
        ts = now_ms()
        meta_text = json.dumps(meta or {}, ensure_ascii=False)
        with self.connect() as conn:
            row = conn.execute('SELECT id, title, model_id, model_kind FROM chats WHERE id = ?', (chat_id,)).fetchone()
            if not row:
                raise KeyError('Chat not found')
            conn.execute('INSERT INTO messages(id,chat_id,role,content,reasoning,model_id,created_at,meta) VALUES(?,?,?,?,?,?,?,?)',
                         (msg_id, chat_id, role, content, reasoning, model_id, ts, meta_text))
            title = row['title']
            if role == 'user' and title.strip().lower() in ('new chat', 'nova conversa', 'untitled', ''):
                clean = ' '.join(content.split())
                title = clean[:56] + ('…' if len(clean) > 56 else '')
                if not title:
                    title = 'New chat'
            chat_model = row['model_id'] or model_id
            chat_kind = row['model_kind']
            if model_id:
                chat_model = model_id
            conn.execute('UPDATE chats SET title = ?, model_id = ?, updated_at = ? WHERE id = ?',
                         (title, chat_model, ts, chat_id))
            msg = conn.execute('SELECT * FROM messages WHERE id = ?', (msg_id,)).fetchone()
        return self._message_row(msg)

    def delete_message(self, chat_id, message_id):
        with self.connect() as conn:
            cur = conn.execute('DELETE FROM messages WHERE id = ? AND chat_id = ?', (message_id, chat_id))
            if cur.rowcount:
                conn.execute('UPDATE chats SET updated_at = ? WHERE id = ?', (now_ms(), chat_id))
            return cur.rowcount > 0

    def get_settings(self):
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = 'ui'").fetchone()
        if not row:
            return {}
        try:
            value = json.loads(row['value'])
            return value if isinstance(value, dict) else {}
        except ValueError:
            return {}

    def save_settings(self, patch):
        current = self.get_settings()
        if isinstance(patch, dict):
            current.update(patch)
        with self.connect() as conn:
            conn.execute("INSERT INTO settings(key,value) VALUES('ui',?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                         (json.dumps(current, ensure_ascii=False),))
        return current

class AriaManager:
    def __init__(self, aria_dir: Path, port: int, log_path: Path):
        self.aria_dir = aria_dir
        self.port = port
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = None
        self.model = None
        self.state = {'status': 'starting', 'active_model': None, 'error': None}
        self.lock = threading.RLock()

    def python_exe(self):
        for rel in ('.venv/Scripts/python.exe', '.venv/bin/python'):
            candidate = self.aria_dir / rel
            if candidate.is_file():
                return str(candidate)
        return sys.executable

    def _kill(self):
        proc = self.proc
        self.proc = None
        if not proc or proc.poll() is not None:
            return
        if os.name == 'nt':
            subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        try:
            proc.wait(timeout=5)
        except Exception:
            pass

    def _health(self):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=1.5)
        try:
            conn.request('GET', '/health')
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                return True, json.loads(body.decode('utf-8'))
            return False, f'Aria health returned {resp.status}'
        except Exception as exc:
            return False, str(exc)
        finally:
            conn.close()

    def start(self, model):
        with self.lock:
            self.state = {'status': 'loading', 'active_model': model['id'], 'error': None}
            self._kill()
            log = open(self.log_path, 'ab', buffering=0)
            try:
                log.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} starting {model['id']} on port {self.port} ---\n".encode())
            except OSError:
                pass
            cmd = [self.python_exe(), 'aria.py', 'serve', model['path'], '--host', '127.0.0.1', '--port', str(self.port)]
            flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
            env = os.environ.copy()
            env.pop('ARIA_WEB', None)
            try:
                self.proc = subprocess.Popen(cmd, cwd=str(self.aria_dir), stdout=log, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, creationflags=flags, env=env)
            finally:
                log.close()
            deadline = time.time() + 180
            last_error = 'Timed out waiting for Aria'
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    last_error = f'Aria exited with code {self.proc.returncode}'
                    break
                ok, info = self._health()
                if ok:
                    self.model = model
                    self.state = {'status': 'ready', 'active_model': model['id'], 'error': None}
                    return self.state
                last_error = info if isinstance(info, str) else last_error
                time.sleep(0.3)
            self._kill()
            tail = ''
            try:
                tail = self.log_path.read_text(encoding='utf-8', errors='ignore')[-1200:]
            except OSError:
                pass
            message = last_error + (('\n' + tail.strip()) if tail.strip() else '')
            self.state = {'status': 'error', 'active_model': model['id'], 'error': message}
            raise RuntimeError(message)

    def stop(self):
        with self.lock:
            self._kill()
            self.state = {'status': 'stopped', 'active_model': self.state.get('active_model'), 'error': None}

MIME = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.mjs': 'text/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.woff2': 'font/woff2',
    '.woff': 'font/woff',
    '.ico': 'image/x-icon',
    '.txt': 'text/plain; charset=utf-8',
}

def make_handler(db: ChatDB, manager: AriaManager, infer_lock: threading.Lock, state_lock: threading.Lock, models_ref, web_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        server_version = 'AriaChat/1.0'

        def log_message(self, fmt, *args):
            sys.stderr.write(f'[aria-chat] {self.address_string()} - {fmt % args}\n')
            sys.stderr.flush()

        def _cors(self):
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Headers', 'Authorization, Content-Type')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, PUT, PATCH, DELETE, OPTIONS')

        def _send_bytes(self, code, body, content_type, extra=None):
            self.send_response(code)
            self._cors()
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            if extra:
                for key, value in extra.items():
                    self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code, payload):
            body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self._send_bytes(code, body, 'application/json; charset=utf-8')

        def _send_error(self, code, message, err_type='invalid_request_error'):
            self._send_json(code, {'error': {'message': message, 'type': err_type, 'code': code}})

        def _read_json(self, required=True):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                raw = self.rfile.read(length) if length > 0 else b''
                if not raw:
                    if required:
                        raise ValueError('Expected JSON body')
                    return {}
                data = json.loads(raw.decode('utf-8'))
                if not isinstance(data, dict):
                    raise ValueError('JSON body must be an object')
                return data
            except Exception as exc:
                self._send_error(400, f'Invalid JSON body: {exc}')
                return None

        def _status_payload(self):
            with state_lock:
                st = dict(manager.state)
                active = next((m for m in models_ref if m['id'] == st.get('active_model')), None)
            return {
                'status': st.get('status'),
                'active_model': st.get('active_model'),
                'error': st.get('error'),
                'active': active,
                'models_count': len(models_ref),
                'aria_url': f'http://127.0.0.1:{manager.port}',
            }

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ('/api/health', '/api/status'):
                payload = self._status_payload()
                if path == '/api/health':
                    payload = {'status': 'ok', 'service': 'aria-chat', 'aria': payload}
                self._send_json(200, payload)
                return
            if path == '/api/models':
                status = self._status_payload()
                self._send_json(200, {'models': models_ref, 'active': status['active_model'], 'status': status})
                return
            if path == '/api/chats':
                query = parse_qs(parsed.query).get('q', [''])[0].strip()
                self._send_json(200, {'chats': db.list_chats(query or None)})
                return
            if path.startswith('/api/chats/'):
                chat_id = path[len('/api/chats/'):].strip('/')
                chat = db.get_chat(chat_id)
                if not chat:
                    self._send_error(404, 'Chat not found', 'not_found_error')
                    return
                self._send_json(200, chat)
                return
            if path == '/api/settings':
                self._send_json(200, {'settings': db.get_settings()})
                return
            if path.startswith('/v1/'):
                self._proxy_openai('GET', path)
                return
            if path.startswith('/api/'):
                self._send_error(404, f'Unknown endpoint: {path}', 'not_found_error')
                return
            self._serve_static(path)

        def _serve_static(self, path):
            if path == '/':
                rel = 'index.html'
            else:
                rel = path.lstrip('/')
            dist = web_dir.resolve()
            target = (dist / rel).resolve()
            try:
                target.relative_to(dist)
            except ValueError:
                self._send_error(403, 'Forbidden', 'forbidden')
                return
            if not target.is_file():
                target = dist / 'index.html'
            if not target.is_file():
                body = ('<!doctype html><meta charset="utf-8"><title>Aria Chat</title>'
                        '<body style="background:#050505;color:#eee;font-family:sans-serif;padding:40px">'
                        '<h1>Aria Chat</h1><p>Frontend not built. Run <code>bun run build</code> in <code>aria/web</code>, '
                        'or use <code>bun run dev</code> with the Vite proxy.</p></body>').encode()
                self._send_bytes(200, body, 'text/html; charset=utf-8')
                return
            data = target.read_bytes()
            ctype = MIME.get(target.suffix.lower()) or mimetypes.guess_type(str(target))[0] or 'application/octet-stream'
            extra = {'Cache-Control': 'no-cache'} if target.name == 'index.html' else {}
            if '/assets/' in path:
                extra = {'Cache-Control': 'public, max-age=31536000, immutable'}
            self._send_bytes(200, data, ctype, extra)

        def do_PUT(self):
            path = urlparse(self.path).path
            if path == '/api/settings':
                body = self._read_json()
                if body is None:
                    return
                saved = db.save_settings(body)
                self._send_json(200, {'settings': saved})
                return
            self._send_error(404, f'Unknown endpoint: {path}', 'not_found_error')

        def do_PATCH(self):
            path = urlparse(self.path).path
            if path.startswith('/api/chats/'):
                chat_id = path[len('/api/chats/'):].strip('/')
                body = self._read_json()
                if body is None:
                    return
                chat = db.update_chat(chat_id, body)
                if not chat:
                    self._send_error(404, 'Chat not found', 'not_found_error')
                    return
                self._send_json(200, chat)
                return
            self._send_error(404, f'Unknown endpoint: {path}', 'not_found_error')

        def do_DELETE(self):
            path = urlparse(self.path).path
            if path == '/api/chats':
                db.clear_chats()
                self._send_json(200, {'ok': True})
                return
            if path.startswith('/api/chats/'):
                rest = path[len('/api/chats/'):]
                parts = [p for p in rest.split('/') if p]
                if len(parts) == 1:
                    if db.delete_chat(parts[0]):
                        self._send_json(200, {'ok': True})
                    else:
                        self._send_error(404, 'Chat not found', 'not_found_error')
                    return
                if len(parts) == 3 and parts[1] == 'messages':
                    if db.delete_message(parts[0], parts[2]):
                        self._send_json(200, {'ok': True})
                    else:
                        self._send_error(404, 'Message not found', 'not_found_error')
                    return
            self._send_error(404, f'Unknown endpoint: {path}', 'not_found_error')

        def do_POST(self):
            path = urlparse(self.path).path
            if path == '/api/models/select':
                body = self._read_json()
                if body is None:
                    return
                model_id = str(body.get('id', ''))
                model = next((m for m in models_ref if m['id'] == model_id), None)
                if not model:
                    self._send_error(404, f'Model not found: {model_id}', 'not_found_error')
                    return
                if not infer_lock.acquire(blocking=False):
                    self._send_error(409, 'A generation is in progress. Stop it before switching models.', 'conflict_error')
                    return
                try:
                    try:
                        with state_lock:
                            manager.state = {'status': 'loading', 'active_model': model_id, 'error': None}
                        manager.start(model)
                        db.save_settings({'active_model': model_id})
                        with state_lock:
                            st = dict(manager.state)
                    except Exception as exc:
                        with state_lock:
                            st = dict(manager.state)
                        self._send_json(500, {'error': {'message': str(exc), 'type': 'server_error', 'code': 500}, 'status': st})
                        return
                    self._send_json(200, {'status': st, 'active': model})
                finally:
                    infer_lock.release()
                return
            if path == '/api/chats':
                body = self._read_json()
                if body is None:
                    return
                chat = db.create_chat(body.get('title') or 'New chat', body.get('model_id'), body.get('model_kind'))
                self._send_json(201, chat)
                return
            if path.startswith('/api/chats/'):
                parts = [p for p in path[len('/api/chats/'):].split('/') if p]
                if len(parts) == 2 and parts[1] == 'messages':
                    chat_id = parts[0]
                    body = self._read_json()
                    if body is None:
                        return
                    try:
                        message = db.add_message(chat_id, str(body.get('role', 'user')), str(body.get('content', '')),
                                                 reasoning=body.get('reasoning'), model_id=body.get('model_id'),
                                                 meta=body.get('meta'))
                    except KeyError:
                        self._send_error(404, 'Chat not found', 'not_found_error')
                        return
                    except ValueError as exc:
                        self._send_error(400, str(exc))
                        return
                    self._send_json(201, {'message': message, 'chat': db.get_chat(chat_id)})
                    return
            if path == '/api/settings':
                body = self._read_json()
                if body is None:
                    return
                saved = db.save_settings(body)
                self._send_json(200, {'settings': saved})
                return
            if path in ('/api/infer/chat', '/api/infer/completion'):
                body = self._read_json()
                if body is None:
                    return
                self._proxy_inference(path, body)
                return
            if path.startswith('/v1/'):
                body = self._read_json(required=False)
                if body is None:
                    return
                self._proxy_openai('POST', path, body)
                return
            self._send_error(404, f'Unknown endpoint: {path}', 'not_found_error')

        def _proxy_openai(self, method, path, body=None):
            with state_lock:
                st = dict(manager.state)
            if st.get('status') != 'ready':
                self._send_error(503, 'Aria is not ready yet. Wait for the model to finish loading.', 'service_unavailable')
                return
            if not infer_lock.acquire(timeout=2):
                self._send_error(409, 'Another generation is already running.', 'conflict_error')
                return
            body_bytes = json.dumps(body, ensure_ascii=False).encode('utf-8') if body is not None else None
            headers = {'Content-Type': 'application/json'} if body_bytes is not None else {}
            conn = http.client.HTTPConnection('127.0.0.1', manager.port, timeout=900)
            try:
                try:
                    conn.request(method, path, body_bytes, headers)
                    resp = conn.getresponse()
                except Exception as exc:
                    self._send_error(502, f'Aria API request failed: {exc}', 'bad_gateway')
                    return
                ctype = resp.getheader('Content-Type', 'application/json; charset=utf-8')
                if 'text/event-stream' in ctype and resp.status < 400:
                    self.send_response(resp.status)
                    self._cors()
                    self.send_header('Content-Type', ctype)
                    self.send_header('Cache-Control', 'no-cache')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    try:
                        while True:
                            line = resp.readline()
                            if not line:
                                break
                            self.wfile.write(line)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        pass
                else:
                    data = resp.read()
                    self.send_response(resp.status)
                    self._cors()
                    self.send_header('Content-Type', ctype)
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
                infer_lock.release()

        def _proxy_inference(self, path, body):
            with state_lock:
                st = dict(manager.state)
                active = next((m for m in models_ref if m['id'] == st.get('active_model')), None)
            if st.get('status') != 'ready' or not active:
                self._send_error(503, 'Aria is not ready yet. Wait for the model to finish loading.', 'service_unavailable')
                return
            if path == '/api/infer/chat' and not active.get('chat'):
                self._send_error(400, 'This model is a completion-only base model and does not support chat completions. Use completion mode or select a chat-capable model.')
                return
            if not infer_lock.acquire(timeout=2):
                self._send_error(409, 'Another generation is already running.', 'conflict_error')
                return
            payload = dict(body)
            payload['model'] = active['id']
            target = '/v1/chat/completions' if path == '/api/infer/chat' else '/v1/completions'
            body_bytes = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            conn = http.client.HTTPConnection('127.0.0.1', manager.port, timeout=900)
            try:
                try:
                    conn.request('POST', target, body_bytes, {'Content-Type': 'application/json'})
                    resp = conn.getresponse()
                except Exception as exc:
                    self._send_error(502, f'Aria API request failed: {exc}', 'bad_gateway')
                    return
                if resp.status >= 400:
                    data = resp.read()
                    self.send_response(resp.status)
                    self._cors()
                    self.send_header('Content-Type', resp.getheader('Content-Type', 'application/json; charset=utf-8'))
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if payload.get('stream'):
                    self.send_response(200)
                    self._cors()
                    self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                    self.send_header('Cache-Control', 'no-cache')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    try:
                        while True:
                            line = resp.readline()
                            if not line:
                                break
                            self.wfile.write(line)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        pass
                else:
                    data = resp.read()
                    self.send_response(200)
                    self._cors()
                    self.send_header('Content-Type', 'application/json; charset=utf-8')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
                infer_lock.release()

    return Handler

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--aria-port', type=int, default=8010)
    parser.add_argument('--model', default=None, help='Pack filename/id/path to load initially')
    parser.add_argument('--web-dir', default=None, help='Path to the built web UI (default: aria/web/dist)')
    parser.add_argument('--db', default=str(DEFAULT_DB))
    args = parser.parse_args()


    aria_dir = ROOT
    web_dir = detect_web_dir(args.web_dir)
    models = list_models(aria_dir)
    if not models:
        raise SystemExit(f'No .aria packs found in {aria_dir / "models"}')
    db = ChatDB(Path(args.db))
    log_path = Path(args.db).resolve().parent / 'aria-server.log'
    manager = AriaManager(aria_dir, args.aria_port, log_path)
    infer_lock = threading.Lock()
    state_lock = threading.Lock()
    models_ref = models

    saved = db.get_settings().get('active_model')
    wanted = args.model or saved or next((m['id'] for m in models if m['id'] == 'qwen3.5-2b-mixed-ctx8192.aria'),
                                         models[0]['id'])
    wanted_name = Path(wanted).name if wanted else wanted
    initial = next((m for m in models if m['id'] == wanted_name), None)
    if not initial:
        # allow passing model label/base name or unique substring
        matches = [m for m in models if wanted_name.lower() in m['id'].lower()]
        initial = matches[0] if len(matches) == 1 else None
    if not initial:
        raise SystemExit(f'Model not found: {wanted}')
    with state_lock:
        manager.state = {'status': 'loading', 'active_model': initial['id'], 'error': None}

    def boot():
        try:
            manager.start(initial)
            db.save_settings({'active_model': initial['id']})
        except Exception as exc:
            sys.stderr.write(f'[aria-chat] initial model failed: {exc}\n')
            sys.stderr.flush()

    threading.Thread(target=boot, daemon=True).start()
    atexit.register(manager.stop)
    handler = make_handler(db, manager, infer_lock, state_lock, models_ref, web_dir)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.daemon_threads = True
    base = f'http://{args.host}:{args.port}'
    print(f'Aria Chat listening on {base}', flush=True)
    print(f'  Aria:  {aria_dir} (managed port {args.aria_port})', flush=True)
    print(f'  Web:   {web_dir}', flush=True)
    print(f'  Models: {len(models)} packs | initial {initial["id"]}', flush=True)
    print(f'  DB:    {Path(args.db).resolve()}', flush=True)
    print(f'  Open:  {base}/', flush=True)
    print(f'  API:   {base}/v1/models | {base}/api/chats | {base}/api/models', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        manager.stop()
        server.server_close()

if __name__ == '__main__':
    main()
