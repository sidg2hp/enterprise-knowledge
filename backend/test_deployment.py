import concurrent.futures
from fastapi.testclient import TestClient
from deployment import app
client=TestClient(app)
def ask(word):
    return client.post('/api/query',json={'query':f'What is the {word} policy?', 'documents':[{'filename':'policy.md','text':f'The {word} policy requires approval from the {word} manager.'}]}).json()
def test_samples_and_real_citations():
    data=client.get('/api/documents').json()
    response=client.post('/api/query',json={'query':'What is our remote work policy?', 'documents':[{'filename':s['filename'],'text':s['text']} for s in data['sources']]}).json()
    assert not response['abstained']
    assert response['citations'] and 'three days' in response['response']
def test_request_corpora_are_isolated():
    with concurrent.futures.ThreadPoolExecutor() as pool:
        first,second=list(pool.map(ask,['amber','cobalt']))
    assert 'amber' in first['response'] and 'cobalt' not in first['response']
    assert 'cobalt' in second['response'] and 'amber' not in second['response']
def test_abstention_and_input_validation():
    response=client.post('/api/query',json={'query':'quantum bananas', 'documents':[{'filename':'note.txt','text':'Employees work remotely.'}]}).json()
    assert response['abstained']
    assert client.post('/api/documents',json={'filename':'bad.exe','text':'hello'}).status_code==400
    assert client.post('/api/query',json={'query':'x','documents':[]}).status_code==422
