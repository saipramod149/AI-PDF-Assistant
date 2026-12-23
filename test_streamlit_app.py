import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from streamlit.testing.v1 import AppTest
import rag_engine

ROOT = Path(__file__).parent
def vectors(texts):
    return np.array([[1+t.lower().count("budget")+t.count("85,000"),1+t.lower().count("completion"),.1] for t in texts],dtype=np.float32)

class WebTests(unittest.TestCase):
    def test_sample_and_query(self):
        with patch("rag_engine.build_index",side_effect=lambda path:original_index(path,embedder=vectors)), patch("rag_engine.retrieve",side_effect=lambda doc,q,k:original_search(doc,q,k,embedder=vectors)):
            app=AppTest.from_file(str(ROOT/"streamlit_app.py"),default_timeout=20).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.title[0].value,"AI PDF Assistant")
            next(b for b in app.button if b.label=="Build index").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Indexed sample.pdf" in x.value for x in app.success))
            app.text_input[0].set_value("What is the project budget?")
            next(b for b in app.button if b.label=="Find relevant passages").click().run()
            self.assertFalse(app.exception)
            self.assertIn("PDF page 1",app.expander[0].label)
            self.assertTrue(any("85,000" in x.value for x in app.text))
            next(b for b in app.button if b.label=="Clear index").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.expander)
original_index=rag_engine.build_index
original_search=rag_engine.retrieve
if __name__=="__main__":
    unittest.main(verbosity=2)
