"""Allowlisted, sandboxed stdio MCP. Coordination only; never agent_execute."""
import json
import os
import signal
from pathlib import Path
import queue
import subprocess
import threading
from sandboxing import NODE, command, environment

ALLOWED = frozenset('swarm_init swarm_status agent_spawn agent_list task_create task_list task_update task_status'.split())

class RufloUnavailable(RuntimeError):
    pass

class Ruflo:
    def __init__(self, root, workspace, timeout=20):
        self.root = Path(root).resolve()
        self.workspace = Path(workspace).resolve()
        if not self.workspace.is_relative_to(self.root):
            raise ValueError('Ruflo workspace must be inside its isolated root')
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.counter = 0
        self.lock = threading.Lock()
        self.messages = queue.Queue()
        policy = self.workspace / '.harness/mcp-policy.json'
        policy.parent.mkdir(exist_ok=True)
        policy.write_text(json.dumps({'maxToolCallsPerTurn': 100, 'turnWindowMs': 60000,
                                     'auditLog': {'required': True}}))
        self.stderr = (self.workspace / 'ruflo.stderr.log').open('w')
        cli = self.root / 'runtime/node_modules/ruflo/bin/ruflo.js'
        self.process = subprocess.Popen(command(self.root, [NODE, cli, 'mcp', 'start', '--tools', ','.join(sorted(ALLOWED))]),
            cwd=self.workspace, env=environment(self.root), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.stderr, text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self._read, daemon=True).start()
        try:
            self.info = self.rpc('initialize', {'protocolVersion':'2024-11-05',
                'capabilities':{}, 'clientInfo':{'name':'icaif-dot-sidecar','version':'1.0.0'}})
            self._send({'jsonrpc':'2.0','method':'notifications/initialized'})
            actual = {t['name'] for t in self.rpc('tools/list')['tools']}
            if actual != ALLOWED:
                raise RufloUnavailable('unexpected advertised MCP tools: ' + repr(actual))
        except BaseException:
            self.close()
            raise

    def _read(self):
        for line in self.process.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if isinstance(message, dict) and 'id' in message:
                self.messages.put(message)
        self.messages.put({'eof':True})

    def _send(self, body):
        if self.process.poll() is not None:
            raise RufloUnavailable('MCP process exited')
        try:
            self.process.stdin.write(json.dumps(body) + '\n')
            self.process.stdin.flush()
        except (BrokenPipeError,OSError) as e:raise RufloUnavailable('MCP transport failed') from e

    def rpc(self, method, params=None):
        params = params or {}
        if method == 'tools/call' and params.get('name') not in ALLOWED:
            raise PermissionError('MCP tool is outside the coordinator allowlist')
        with self.lock:
            self.counter += 1
            wanted = self.counter
            self._send({'jsonrpc':'2.0','id':wanted,'method':method,'params':params})
            try:
                response = self.messages.get(timeout=self.timeout)
            except queue.Empty:
                raise RufloUnavailable('MCP response timed out')
            if response.get('eof'):
                raise RufloUnavailable('MCP startup/transport failed; inspect ruflo.stderr.log')
            if response.get('id') != wanted:
                raise RufloUnavailable('MCP response ID mismatch')
            if 'error' in response:
                raise RufloUnavailable(str(response['error']))
            return response['result']

    def call(self, name, arguments=None):
        reply = self.rpc('tools/call', {'name':name,'arguments':arguments or {}})
        chunks = [x['text'] for x in reply.get('content',[]) if x.get('type') == 'text']
        try:data = json.loads('\n'.join(chunks))
        except (ValueError,TypeError) as e:raise RufloUnavailable('malformed MCP tool response') from e
        if not isinstance(data,dict):raise RufloUnavailable('MCP tool response is not an object')
        if reply.get('isError') or data.get('success') is False:
            raise RufloUnavailable(str(data))
        return data

    def close(self):
        if hasattr(self, 'process') and self.process.poll() is None:
            os.killpg(self.process.pid,signal.SIGTERM)
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid,signal.SIGKILL)
                self.process.wait()
        self.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
