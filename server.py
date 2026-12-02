"""Serves the teleoperation page (web/) and its JavaScript dependencies (node_modules/) on 127.0.0.1:8000.

    .venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000        then open http://127.0.0.1:8000/panda.html

The page must come from port 8000: the phone viewer it embeds posts hand poses to that origin only, and the
simulator (panda_server.py) accepts a page from that origin only.
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).parent
app = FastAPI()


@app.middleware('http')
async def revalidate_frontend(request, call_next):
    # The page's own files are always checked against the disk, so an edit shows on the next reload.
    response = await call_next(request)
    path = request.url.path
    if not path.startswith('/deps/') and path.endswith(('.js', '.css', '.html')):
        response.headers['Cache-Control'] = 'no-cache'
    return response


@app.get('/', include_in_schema=False)
def home():
    return RedirectResponse('/panda.html')


app.mount('/deps', StaticFiles(directory=ROOT / 'node_modules'), name='deps')
app.mount('/', StaticFiles(directory=ROOT / 'web'), name='web')
