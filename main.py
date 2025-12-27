#统一入口
import argparse
import os
import shutil
import glob
from modules.document_processor import DocumentProcessor
from modules.image_processor import ImageProcessor
from modules.vector_store import VectorStore
from modules.cloud_api import classify_document
from modules.cloud_api import get_llm_response  # 新增：导入云端大模型调用函数

# 提取核心处理逻辑，供单文件处理和批量处理共同调用
def process_single_paper(file_path, topics, doc_proc, db):
    """
    处理单篇 PDF：解析 -> 分类 -> 移动 -> 索引
    """
    if not file_path.lower().endswith(".pdf"):
        return None

    print(f"\n>>> 正在处理: {os.path.basename(file_path)}")
    
    # 1. 提取文本
    try:
        text = doc_proc.extract_text(file_path)
        if not text.strip():
            print(f"警告: 无法从 {file_path} 提取文本，跳过。")
            return None
    except Exception as e:
        print(f"解析错误 {file_path}: {e}")
        return None
    
    # 2. 调用云端 API 分类
    print(f"正在调用云端 API 识别主题...")
    category = classify_document(text, topics)
    print(f"预测分类为: {category}")

    # 3. 移动文件到目标目录
    target_dir = os.path.join("data", "papers", category)
    os.makedirs(target_dir, exist_ok=True)
    
    # 防止文件名冲突
    base_name = os.path.basename(file_path)
    target_path = os.path.join(target_dir, base_name)
    
    # 如果目标位置已有同名文件，添加简单后缀
    if os.path.exists(target_path):
        target_path = os.path.join(target_dir, f"copy_{base_name}")

    new_path = shutil.move(file_path, target_path)

    # 4. 存入向量数据库
    embedding = doc_proc.get_embedding(text)
    db.add_document(
        embedding, 
        {"path": new_path, "category": category}, 
        str(os.path.basename(new_path))
    )
    print(f"成功整理并索引: {new_path}")
    return new_path

def handle_add_paper(args):
    doc_proc = DocumentProcessor()
    db = VectorStore()
    process_single_paper(args.path, args.topics, doc_proc, db)

def handle_organize_folder(args):
    """
    批量处理逻辑：遍历文件夹内所有 PDF
    """
    doc_proc = DocumentProcessor()
    db = VectorStore()
    
    folder_path = args.folder_path
    if not os.path.isdir(folder_path):
        print(f"错误: {folder_path} 不是一个有效的文件夹。")
        return

    # 获取所有 pdf 文件
    pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.pdf')]
    
    if not pdf_files:
        print("未在该文件夹中找到 PDF 文件。")
        return

    print(f"发现 {len(pdf_files)} 个 PDF 文件，开始一键整理...")
    
    count = 0
    for file_name in pdf_files:
        full_path = os.path.join(folder_path, file_name)
        result = process_single_paper(full_path, args.topics, doc_proc, db)
        if result:
            count += 1
            
    print(f"\n 共处理了 {count}/{len(pdf_files)} 个文件。")

def handle_search_paper(args):
    doc_proc = DocumentProcessor()
    db = VectorStore()
    
    # 1. 向量搜索获取初始结果
    query_embedding = doc_proc.get_embedding(args.query)
    results = db.search_docs(query_embedding)
    
    # 提取结果数据
    ids = results['ids'][0] if results['ids'] else []
    metadatas = results['metadatas'][0] if results['metadatas'] else []
    distances = results['distances'][0] if results['distances'] else []

    if not metadatas:
        print("未找到相关文献！")
        return

    # 2. 准备云端大模型处理的提示信息
    prompt = f"""
    请根据用户查询「{args.query}」，对以下文献进行相关性分析并排序：
    {[(i+1, meta['path'], f"向量距离：{dist:.4f}") for i, (meta, dist) in enumerate(zip(metadatas, distances))]}
    """

    # 3. 调用云端大模型获取二次判断结果
    print("\n正在调用云端大模型进行结果优化...")
    llm_result = get_llm_response(prompt)

    # 4. 输出最终结果
    print("\n===== 云端大模型优化后的相关文献 =====")
    print(llm_result)

def handle_paper_index(args):
    #文件索引功能：仅返回相关文件列表，方便快速定位

    doc_proc = DocumentProcessor()
    db = VectorStore()
    
    # 获取查询的向量
    query_embedding = doc_proc.get_embedding(args.query)
    # 在数据库中搜索
    results = db.search_docs(query_embedding)
    
    metadatas = results['metadatas'][0] if results['metadatas'] else []

    if not metadatas:
        print(f" 未找到与 '{args.query}' 相关的文献。")
        return

    print(f"\n--- 匹配到的文献列表 (关键字: {args.query}) ---")
    for i, meta in enumerate(metadatas, 1):
        # 仅打印路径，方便快速定位
        print(f"[{i}] {meta['path']}")



def handle_search_image(args):
    img_proc = ImageProcessor()
    db = VectorStore()
    query_embedding = img_proc.get_text_embedding(args.query)
    # 支持用户指定返回结果数量，默认为3
    results = db.search_images(query_embedding, n_results=args.limit)
    
    print(f"\n根据查询「{args.query}」找到匹配图片：")
    
    # 提取结果并组合成元组列表，便于排序
    matches = list(zip(
        results['ids'][0],
        results['metadatas'][0],
        results['distances'][0]
    ))
    
    # 按距离升序排序（距离越小越相似）
    matches.sort(key=lambda x: x[2])
    
    for i, (img_id, metadata, distance) in enumerate(matches, 1):
        print(f"[{i}] 路径: {metadata['path']}")
        print(f"   相似度距离: {distance:.4f} (数值越小越匹配)")
    print(f"\n共找到 {len(matches)} 张相关图片")

def main():
    parser = argparse.ArgumentParser(description="AI智能文献与图像管理助手")
    subparsers = parser.add_subparsers(dest="command")

    # 1. 单个添加文献
    add_parser = subparsers.add_parser('add_paper')
    add_parser.add_argument('path', help='PDF文件路径')
    add_parser.add_argument('--topics', default="CV, NLP, RL", help='候选主题')

    # 2. 批量整理文件夹 (新增)
    org_parser = subparsers.add_parser('organize_folder')
    org_parser.add_argument('folder_path', help='包含混乱PDF的文件夹路径')
    org_parser.add_argument('--topics', default="CV, NLP, RL", help='候选主题')

    # 3. 搜索文献
    search_paper_parser = subparsers.add_parser('search_paper')
    search_paper_parser.add_argument('query', help='查询语句')

    # 4. 文件索引命令
    index_parser = subparsers.add_parser('paper_index')
    index_parser.add_argument('query', help='论文标题关键词或内容关键词')


    # 5. 以文搜图
    search_img_parser = subparsers.add_parser('search_image')
    search_img_parser.add_argument('query', help='图片描述词')
    search_img_parser.add_argument('--limit', type=int, default=3, 
                              help='返回结果数量，默认3张')
    

    args = parser.parse_args()

    if args.command == 'add_paper':
        handle_add_paper(args)
    elif args.command == 'organize_folder':
        handle_organize_folder(args)
    elif args.command == 'search_paper':
        handle_search_paper(args)
    elif args.command == 'search_image':
        handle_search_image(args)
    elif args.command == 'paper_index':
        handle_paper_index(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()