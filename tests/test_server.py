import asyncio

import httpx

import server


def get(path):
    async def fetch():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url='http://127.0.0.1:8000',
                                     follow_redirects=False) as client:
            return await client.get(path)
    return asyncio.run(fetch())


def test_serves_the_page_and_always_revalidates_it():
    for path in ('/panda.html', '/panda.js', '/stereo-hand.css', '/stereo-hand-control.js'):
        response = get(path)
        assert response.status_code == 200, path
        assert response.headers['cache-control'] == 'no-cache', path


def test_the_bare_address_goes_to_the_page():
    response = get('/')
    assert response.status_code in (302, 307) and response.headers['location'] == '/panda.html'


def test_serves_the_3d_library_the_page_imports():
    response = get('/deps/three/build/three.module.js')
    assert response.status_code == 200
    assert 'cache-control' not in response.headers or response.headers['cache-control'] != 'no-cache'


def test_refocus_asks_the_phone_app_and_reports_a_phone_that_is_not_there(monkeypatch):
    import sys
    sys.path.insert(0, str(server.ROOT / 'cam-teleop'))
    import receive

    async def post():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url='http://127.0.0.1:8000') as client:
            return await client.post('/api/refocus')

    monkeypatch.setattr(receive, 'refocus', lambda: True)
    assert asyncio.run(post()).status_code == 204

    def unplugged():
        raise OSError('Connect one unlocked, trusted iPhone or select --serial')
    monkeypatch.setattr(receive, 'refocus', unplugged)
    response = asyncio.run(post())
    assert response.status_code == 503 and 'iPhone' in response.json()['detail']
