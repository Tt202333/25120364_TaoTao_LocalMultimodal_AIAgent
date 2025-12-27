# index_image.py - 图像向量入库（前置必要步骤）
import os
from modules.image_processor import ImageProcessor
from modules.vector_store import VectorStore

def index_all_images(image_dir="E:\\Codes\\vs_code_workspace\\LocalMultimodal_AIAgent\\data\\images"):
    """
    批量索引指定目录下的所有图片，生成向量并存储到ChromaDB
    :param image_dir: 图片根目录（默认是你的目标目录）
    """
    # 初始化图像处理器和向量数据库
    img_proc = ImageProcessor()
    db = VectorStore()

    # 校验图片目录是否存在
    if not os.path.isdir(image_dir):
        print(f"错误：图片目录 {image_dir} 不存在，请先创建并放入图片！")
        return

    # 支持的图片格式（可按需扩展）
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')

    # 遍历目录下所有图片文件
    image_files = []
    for root, dirs, files in os.walk(image_dir):  # 递归遍历子目录
        for file in files:
            if file.lower().endswith(supported_formats):
                image_files.append(os.path.join(root, file))

    if not image_files:
        print(f"提示：在 {image_dir} 中未找到支持格式的图片！")
        return

    print(f"发现 {len(image_files)} 张图片，开始批量入库...")

    # 逐个处理图片并入库
    success_count = 0
    for img_path in image_files:
        try:
            # 1. 提取图片特征并生成向量
            img_embedding = img_proc.get_image_embedding(img_path)
            if img_embedding is None:
                print(f"跳过：无法生成 {os.path.basename(img_path)} 的向量")
                continue

            # 2. 构造元数据（图片路径）
            img_metadata = {"path": img_path}
            # 3. 用图片文件名作为唯一ID（避免重复入库）
            img_id = os.path.basename(img_path)

            # 4. 检查是否已入库，避免重复存储
            existing_ids = db.img_collection.get(ids=[img_id])["ids"]
            if existing_ids:
                print(f"跳过：{img_id} 已存在于向量数据库中")
                continue

            # 5. 存入向量数据库
            db.img_collection.add(
                embeddings=[img_embedding],
                metadatas=[img_metadata],
                ids=[img_id]
            )

            success_count += 1
            print(f"成功入库：{os.path.basename(img_path)}")
        except Exception as e:
            print(f"失败：处理 {os.path.basename(img_path)} 时出错 - {e}")

    print(f"\n入库完成！成功处理 {success_count}/{len(image_files)} 张图片")
    print("现在可以使用 search_image 命令进行以文搜图啦！")

if __name__ == "__main__":
    # 直接运行该文件即可批量入库图片
    index_all_images()