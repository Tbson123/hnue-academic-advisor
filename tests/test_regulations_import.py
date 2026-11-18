from scripts.import_fee_scholarship import import_fee_scholarship
from tests.test_fee_scholarship_import import corpus

def test_regulations_use_separate_generation_and_keep_historical_chunks(corpus):
    store,review,assets,_=corpus
    with store.read_connection() as db:
        original=[tuple(r) for r in db.execute('SELECT * FROM knowledge_chunks ORDER BY id')]
    import_fee_scholarship(store,review,assets,corpus_name='regulations')
    with store.read_connection() as db:
        assert db.execute('SELECT chunker_version FROM knowledge_semantic_generations WHERE version_id=2').fetchone()[0]=='regulations-v1'
        assert db.execute('SELECT actor FROM knowledge_metadata_revisions WHERE version_id=2 ORDER BY id DESC LIMIT 1').fetchone()[0]=='regulations-import'
        assert original==[tuple(r) for r in db.execute('SELECT * FROM knowledge_chunks WHERE version_id=1 ORDER BY id')]
        assert db.execute('SELECT verification_status,scope FROM knowledge_metadata_revisions WHERE version_id=2 ORDER BY id DESC LIMIT 1').fetchone()[:]==('NEEDS_REVIEW','UNKNOWN')
