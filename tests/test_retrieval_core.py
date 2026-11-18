import unittest
from src.retrieval.bm25_search import tokenize
from src.retrieval.hybrid_search import reciprocal_rank_fusion
from src.retrieval.search_index import search_documents

class RetrievalCoreTests(unittest.TestCase):
    def test_technical_tokens(self):
        self.assertEqual(tokenize('Wi-Fi USRP B210 1D-CNN k-NN'), ['wi-fi','usrp','b210','1d-cnn','k-nn'])
    def test_rank_fusion_deduplicates_and_sums(self):
        dense=[{'chunk_id':0,'score':.9},{'chunk_id':1,'score':.8}]
        lexical=[{'chunk_id':1,'score':4},{'chunk_id':2,'score':3}]
        fused=reciprocal_rank_fusion(dense,lexical,top_k=3)
        self.assertEqual([x['chunk_id'] for x in fused],[1,0,2])
        self.assertAlmostEqual(fused[0]['score'],1/62+1/61)
        self.assertEqual(fused[0]['dense_rank'],2)
        self.assertEqual(fused[0]['bm25_rank'],1)
    def test_rank_fusion_validates_parameters(self):
        with self.assertRaises(ValueError): reciprocal_rank_fusion([],[],top_k=0)
        with self.assertRaises(ValueError): reciprocal_rank_fusion([],[],rrf_k=0)
    def test_dense_search_rejects_invalid_query_before_model_load(self):
        with self.assertRaises(ValueError): search_documents(' ',3)
        with self.assertRaises(ValueError): search_documents('query',0)

if __name__=='__main__':unittest.main()
