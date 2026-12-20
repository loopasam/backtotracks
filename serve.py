"""Read-only loopback monitor. No file listings and no write operations."""
import argparse,re
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,unquote

class Monitor(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_HEAD(self):self.do_GET()
    def do_GET(self):
        if self.headers.get('Host') not in ('127.0.0.1:'+str(self.server.server_port),'localhost:'+str(self.server.server_port)):return self.send_error(403)
        fn=unquote(urlsplit(self.path).path)
        base=self.server.directory
        if fn in ['/','/index.html']:
            file=Path(__file__).with_name('dashboard.html')
            if not file.exists():
                data=b'<!doctype html><meta http-equiv="refresh" content="4"><title>Back to Tracks</title><main style="font:16px system-ui;margin:5% auto;max-width:780px"><h2>Back to Tracks</h2><div id="a"></div></main><script>fetch("/status.json").then(r=>r.json()).then(s=>a.textContent=s.title+" / "+s.phase+" / "+s.detail)</script>'
                return self.send_bytes(data,'text/html')
        elif fn=='/status.json':file=base/'status.json'
        elif re.fullmatch(r'/files/(source|master|passes/[1-9][0-9]*/(render|Stems/(bass|pad|lead|drums|hats|residual)))\.wav',fn):
            file=base/fn[7:]
            if not file.resolve().is_relative_to(base):return self.send_error(403)
        else:return self.send_error(404)
        if not file.is_file():return self.send_error(404)
        self.send_bytes(file.read_bytes(),{'.html':'text/html; charset=utf-8','.wav':'audio/wav','.json':'application/json'}[file.suffix])
    def send_bytes(self,data,mime):
        i=0;j=len(data)-1
        r=re.fullmatch(r'bytes=(\d+)-(\d*)',self.headers.get('Range',''))
        if r:
            i=int(r[1]);j=min(j,int(r[2] or j))
            if j<i:return self.send_error(416)
        self.send_response(206 if r else 200)
        if r:self.send_header('Content-Range',f'bytes {i}-{j}/{len(data)}')
        self.send_header('Content-Type',mime)
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Length',str(j-i+1))
        self.send_header('Cache-Control','no-store')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        if self.command!='HEAD':
            try:self.wfile.write(data[i:j+1])
            except (ConnectionResetError,BrokenPipeError,ConnectionAbortedError):pass
def run(folder,port):
    with ThreadingHTTPServer(('127.0.0.1',port),Monitor) as s:
        s.directory=Path(folder).resolve()
        print('http://127.0.0.1:'+str(s.server_port)+'/',flush=True)
        s.serve_forever()
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('folder',type=Path)
    a.add_argument('--port',type=int,default=8799)
    p=a.parse_args()
    run(p.folder,p.port)
