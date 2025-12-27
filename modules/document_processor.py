#处理PDF解析和文本向量化

import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer

class DocumentProcessor:
    def __init__(self):
        # 在 CPU 上加载小型文本模型
        self.model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')

    def extract_text(self, pdf_path):
        """提取PDF文字"""
        doc = fitz.open(pdf_path)
        text = ""
        # 提取前3页提取内容（足够用于分类和搜索摘要）
        for page in doc[:3]:
            text += page.get_text()
        return text

    def get_embedding(self, text):
        return self.model.encode(text).tolist()