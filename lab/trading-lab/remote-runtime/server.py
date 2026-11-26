# -*- coding: utf-8 -*-
"""원격 연구 화면을 loopback에서만 제공한다. 원본·인증 파일을 직접 제공하지 않는다."""
import argparse,json,os
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from runtime_config import Settings,RUNTIME


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root');parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args();cfg=Settings(args.project_root)
    os.environ['TRADING_PROJECT_ROOT']=str(cfg.project)
    from collector import state
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route=self.path.split('?',1)[0]
            try:
                if route=='/api/state':body=json.dumps(state(),ensure_ascii=False,allow_nan=False).encode();mime='application/json; charset=utf-8'
                elif route in ('/','/final-review.html') and (RUNTIME/'final-review.html').exists():body=(RUNTIME/'final-review.html').read_bytes();mime='text/html; charset=utf-8'
                elif route in ('/','/index.html'):body=(RUNTIME/'index.html').read_bytes();mime='text/html; charset=utf-8'
                elif route=='/final-review.json':body=(RUNTIME/'final-review.json').read_bytes();mime='application/json; charset=utf-8'
                elif route=='/FINAL_REVIEW_KO.txt':body=(RUNTIME/'FINAL_REVIEW_KO.txt').read_bytes();mime='text/plain; charset=utf-8'
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'");self.end_headers();self.wfile.write(body)
            except (OSError,ValueError):self.send_error(503,'연구 자료 갱신 실패')
        def log_message(self,*_):pass
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print('연구 화면: http://127.0.0.1:'+str(args.port),flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:server.server_close()

if __name__=='__main__':main()
