# 本地 AI 智能文献与图像管理助手 (Local Multimodal AI Agent)

## 1. 项目简介 (Project Introduction)
本项目是一个基于 Python 的本地多模态 AI 智能助手，旨在解决本地大量文献和图像素材管理困难的问题。不同于传统的文件名搜索，本项目利用多模态神经网络技术，实现对内容的**语义搜索**和**自动分类**。本项目有助于理解多模态大模型的实际应用，并且可以在实际日常学习生活中帮助管理本地知识库。

本项目部分功能调用了云端大模型 API 。

## 2. 核心功能列表 (Core Features)

### 2.1 智能文献管理
*   **语义搜索**: 支持使用自然语言提问（如“哪篇论文使用传统方法进行image-dehazing？”）。系统需基于语义理解返回最相关的论文文件。
*   **自动分类与整理**:
    *   **单文件处理**: 添加新论文时，根据指定的主题（如 "CV, NLP, RL"）自动分析内容，将其归类并移动到对应的子文件夹中。
    *   **批量整理**: 支持对现有的混乱文件夹进行“一键整理”，自动扫描所有 PDF，识别主题并归档到相应目录。
*   **文件索引**: 通过关键词进行论文索引，返回相关文件列表，方便快速定位所需文献。

### 2.2 智能图像管理
*   **以文搜图**: 利用多模态图文匹配技术，支持通过自然语言描述（如“sunset on the beach”。注意，本模块使用CLIP，不支持中文自然语言描述）来查找本地图片库中最匹配的图像。

## 3. 环境配置
*   **操作系统**: Windows11
*   **Python 版本**: python3.9

## 4. 依赖环境说明
创建python=3.9的环境后
```bash
conda activate your_env_name
pip install -r requirements.txt
```

## 5. 详细使用说明——如何运行演示？以及运行demo结果截图
*   **添加论文**：
```bash
python main.py add_paper <paper_path> --topics "NLP, CV"
```
这个命令会：解析 PDF -> 问云端模型它是 CV 还是 NLP -> 把 PDF 移入 data/papers/NLP/ 或者 data/papers/CV/ -> 存入数据库。
<img width="1230" alt="" src="examples\PaperClassification_CV.png">
<img width="1230" alt="" src="examples\PaperClassification_NLP.png">
<img width="1230" alt="" src="examples\PaperClassification_RL.png">

*   **运行一键整理**：假设有一个文件夹，里面有一堆杂乱的论文
```bash
python main.py organize_folder <floder_path> --topics "CV, NLP, RL"
```
<img width="1230" alt="" src="examples\PaperClassification_unbatched.png">
<img width="1230" alt="" src="examples\PaperClassification_batched.png">

*   **语义搜索论文**：
```bash
python main.py search_paper "哪篇论文使用传统方法进行image-dehazing？"
```
<img width="1230" alt="" src="examples\PaperSearching.png">

*   **文件索引**：
```bash
python main.py paper_index "NLP"
```
<img width="1230" alt="" src="examples\PaperIndex.png">

*   **以文搜图**：
前置：需要先要把image（代码中指定了文件夹）入数据库。
```bash
python index_images.py
```
随后可使用该功能查找最相近的image。注意因为使用CLIP，所以图像描述需使用英文，使用中文会出错！
```bash
python main.py search_image "sunset on the beach"
```
<img width="1230" alt="" src="examples\ImageSearching.png">

## 6. 技术选型说明
*   **云端API**：`DeepSeek-chat`(本人Google账号被封了，没法使用Gemini的API)在添加论文、运行一键整理、语义搜索论文三个功能中进行了调用，未在以文搜图和文件索引功能中进行调用。
*   **文本嵌入**: `SentenceTransformers` (`all-MiniLM-L6-v2`)
*   **图像嵌入**: `CLIP` (`ViT-B-32`)
*   **向量数据库**: `ChromaDB` 