"""Stateless public demo: each query receives a browser-owned document corpus."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
try:
    from .knowledge import DocumentStore, DocumentError, ingest_document
    from .graph import app_graph
    from .finance_api import router as finance_router
    from .evaluation import evaluate_grounding
except ImportError:
    from knowledge import DocumentStore, DocumentError, ingest_document
    from graph import app_graph
    from finance_api import router as finance_router
    from evaluation import evaluate_grounding

app = FastAPI(title="Knowwise public demo", version="0.3.0")
app.include_router(finance_router, prefix="/api")
MAX_CORPUS_BYTES = 200 * 1024
class Source(BaseModel):
    filename: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=65536)
class Query(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    documents: list[Source] = Field(min_length=1, max_length=10)

def inspect(source: Source):
    try:
        document = ingest_document(source.filename, source.text.encode('utf-8'))
    except DocumentError as error:
        raise HTTPException(400, str(error)) from error
    if document['size_bytes'] > 64 * 1024:
        raise HTTPException(413, 'Each source must be at most 64 KiB.')
    return {key:document[key] for key in ['document_id','filename','extension','size_bytes']} | {'chunk_count':len(document['chunks']), 'text':source.text}

@app.get('/api/healthz')
def health():
    return {'status':'ok','mode':'stateless-extractive','storage':'browser-owned corpus'}

@app.get('/api/documents')
def samples():
    sources = [inspect(Source(**source)) for source in json.loads((Path(__file__).parent/'demo_sources.json').read_text(encoding='utf-8'))]
    return {'documents':[{k:v for k,v in source.items() if k!='text'} for source in sources], 'sources':sources, 'sample_data':True}

@app.post('/api/documents')
def validate_source(source:Source):
    return inspect(source)

@app.post('/api/query')
def query(payload:Query):
    if sum(len(source.text.encode('utf-8')) for source in payload.documents) > MAX_CORPUS_BYTES:
        raise HTTPException(413,'The demo corpus must be at most 200 KiB.')
    started = perf_counter()
    with TemporaryDirectory(prefix='knowwise-query-') as temporary:
        store = DocumentStore(Path(temporary)/'documents.json')
        for source in payload.documents:
            inspect(source)
            store.upsert(ingest_document(source.filename, source.text.encode('utf-8')))
        result = app_graph.invoke({'query':payload.query.strip(), 'document_store':store})
        evidence = result.get('evidence',[])
        citations = result.get('citations',[])
        return {
            'request_id':str(uuid.uuid4()), 'response':result.get('response',''),
            'domain':result.get('domain','GENERAL'), 'domain_metadata':result.get('domain_metadata',{}),
            'generation_mode':result.get('generation_mode','extractive'),
            'retrieval':{'mode':evidence[0].get('retriever_mode','bm25') if evidence else 'bm25','result_count':len(evidence)},
            'citations':citations, 'evidence':evidence, 'abstained':result.get('abstained',False),
            'evaluation':evaluate_grounding(result.get('response',''),evidence,citations,result.get('abstained',False)),
            'latency_ms':round((perf_counter()-started)*1000,2), 'storage':'request-scoped; discarded after response',
        }
