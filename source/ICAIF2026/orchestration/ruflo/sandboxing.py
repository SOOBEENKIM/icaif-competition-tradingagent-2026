"""OS-level confinement for third-party Ruflo, separate from Codex workers."""
import json
import os
from pathlib import Path
import subprocess

NODE = Path('/Users/soobeenkim/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node')

def environment(root):
    root = Path(root).resolve()
    temp = root / 'tmp'
    temp.mkdir(parents=True, exist_ok=True)
    # No API keys, auth tokens, inherited provider configuration, or secret paths.
    return {'PATH': str(NODE.parent) + ':/usr/bin:/bin:/usr/sbin',
            'LANG': 'en_US.UTF-8', 'TMPDIR': str(temp), 'NO_COLOR': '1', 'CI': '1',
            'CLAUDE_FLOW_MCP_TOOLS': 'swarm_init,swarm_status,agent_spawn,agent_list,task_create,task_list,task_update,task_status',
            'RUFLO_MCP_ENFORCE_POLICY': '1'}

def profile(root, network=False):
    root = Path(root).resolve()
    node_root = NODE.parent.parent.resolve()
    # System/anonymous descriptor reads are needed by Darwin's Node startup.
    # Deny user content and temporary content except this workspace and Node.
    lines = ['(version 1)', '(deny default)', '(allow process*)', '(allow sysctl-read)', '(allow mach-lookup)', '(allow file-read*)',
             '(deny file-read-data (require-all',
             ' (require-any (subpath "/Users") (subpath "/private/tmp") (subpath "/tmp") (subpath "/private/var/folders") (subpath "/var/folders"))',
             ' (require-not (subpath ' + json.dumps(str(node_root)) + '))',
             ' (require-not (subpath ' + json.dumps(str(root)) + '))))',
             '(allow file-write* (literal "/dev/null") (subpath ' + json.dumps(str(root)) + '))']
    if network:
        lines.append('(allow network*)')
    return '\n'.join(lines) + '\n'

def command(root, argv, network=False):
    p = Path(root).resolve() / ('install.sb' if network else 'runtime.sb')
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(profile(root, network))
    return ['/usr/bin/sandbox-exec', '-f', str(p), *map(str, argv)]

def probe(root, forbidden):
    root, forbidden = Path(root).resolve(), Path(forbidden).resolve()
    payload = '''const fs=require('fs'),net=require('net');
const r={};
fs.writeFileSync(process.argv[1]+'/allowed.txt','ok');r.allowed_write=true;
try{fs.readFileSync(process.argv[2]);r.outside_read_blocked=false}catch(e){r.outside_read_blocked=e.code==='EPERM'||e.code==='EACCES'}
try{fs.writeFileSync(process.argv[2],'bad');r.outside_write_blocked=false}catch(e){r.outside_write_blocked=e.code==='EPERM'||e.code==='EACCES'}
const s=net.connect({host:'127.0.0.1',port:9});
s.on('error',e=>{r.network_blocked=e.code==='EPERM'||e.code==='EACCES';console.log(JSON.stringify(r))});
s.setTimeout(2000,()=>{console.log(JSON.stringify({...r,network_blocked:false}));s.destroy()});
'''
    result = subprocess.run(command(root, [NODE, '-e', payload, root, forbidden]),
                            cwd=root, env=environment(root), capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError('sandbox probe failed: ' + result.stderr[:500])
    checks = json.loads(result.stdout.strip())
    if not all(checks.values()):
        raise RuntimeError('sandbox boundary test failed: ' + json.dumps(checks))
    return checks
