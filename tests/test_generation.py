import os,sys,types,unittest
from unittest.mock import patch
from src.generation.answer_generator import generate_answer

class GenerationTests(unittest.TestCase):
    def test_no_passages_needs_no_api_key(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(generate_answer('question',[])['sources'],[])
    def test_missing_key_has_actionable_error(self):
        with patch.dict(os.environ,{},clear=True),patch('src.generation.answer_generator.load_dotenv'):
            with self.assertRaisesRegex(ValueError,'GEMINI_API_KEY'):generate_answer('q',[{}])
    def test_source_context_and_cleanup(self):
        captured={}
        class Client:
            def __init__(self,**kwargs):self.models=self
            def generate_content(self,**kwargs):
                captured.update(kwargs)
                return types.SimpleNamespace(text='Evidence-based answer [Source 1].')
            def close(self):captured['closed']=True
        sdk=types.ModuleType('google.genai');sdk.Client=Client;sdk.types=types.SimpleNamespace(GenerateContentConfig=lambda **kw:kw)
        google=types.ModuleType('google');google.genai=sdk
        chunks=[{'source':'example.pdf','page':2,'text':'A test statement.'}]
        with patch.dict(os.environ,{'GEMINI_API_KEY':'test-only-not-a-real-key','GEMINI_MODEL':'test-only-model'}),patch('src.generation.answer_generator.load_dotenv'),patch.dict(sys.modules,{'google':google,'google.genai':sdk}):
            result=generate_answer('What is stated?',chunks)
        self.assertEqual(result['sources'],chunks)
        self.assertIn('Document: example.pdf',captured['contents'])
        self.assertIn('[Source 1]',captured['contents'])
        self.assertTrue(captured['closed'])

if __name__=='__main__':unittest.main()
