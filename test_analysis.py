from app import app

with app.test_client() as client:
    resp = client.get('/analysis')
    print('Status:', resp.status_code)
    if resp.status_code == 200:
        print('Analysis page loaded successfully')
        print('Has graphs:', 'graphJSON' in str(resp.data))
    else:
        print('Error:', resp.data.decode())
