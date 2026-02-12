from app import app

with app.test_client() as client:
    resp = client.get('/analysis')
    content = resp.data.decode()
    print('Status:', resp.status_code)
    print('Content length:', len(content))
    print('Has var graphs:', 'var graphs' in content)
    print('Has Plotly.plot:', 'Plotly.plot' in content)
    if 'Error' in content[:200]:
        print('Error found:', content[:500])
