import tempfile,unittest
from pathlib import Path
import fitz
from src.ingestion.pdf_loader import extract_pdf_layout
from src.ingestion.structure_detector import detect_document_structure
from src.ingestion.document_parser import build_document_structure
from src.ingestion.chunker import chunk_document_sections

class IngestionTests(unittest.TestCase):
    def test_pdf_to_chunks_retains_text_and_source(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'synthetic_example.pdf';doc=fitz.open()
            for n in [1,2]:
                page=doc.new_page();page.insert_text((72,72),f'Section {n}',fontsize=20)
                page.insert_text((72,120),f'The retrieval example contains evidence on page {n}.',fontsize=11)
            doc.save(path);doc.close();pages=extract_pdf_layout(path)
            self.assertEqual([x['page'] for x in pages],[1,2])
            chunks=chunk_document_sections(build_document_structure(detect_document_structure(pages)))
            self.assertTrue(chunks);all_text=' '.join(x['text'] for x in chunks)
            self.assertIn('evidence on page 1',all_text);self.assertIn('evidence on page 2',all_text)
            self.assertTrue(all(x['source']=='synthetic_example.pdf' for x in chunks))

if __name__=='__main__':unittest.main()
