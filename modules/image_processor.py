#处理图片向量化


from sentence_transformers import SentenceTransformer
import os
from PIL import Image

class ImageProcessor:
    def __init__(self):
        # 加载多模态模型（支持图像和文本向量生成，统一向量空间）
        self.model = SentenceTransformer('clip-ViT-B-32')

    def get_image_embedding(self, img_path):
        try:
            # 打开并校验图片
            with Image.open(img_path) as img:
                # 生成图片向量
                img_embedding = self.model.encode(img)
                return img_embedding
        except Exception as e:
            print(f"生成图片向量失败：{e}")
            return None

    def get_text_embedding(self, text):

        try:
            text_embedding = self.model.encode(text)
            return text_embedding
        except Exception as e:
            print(f"生成文本向量失败：{e}")
            return None