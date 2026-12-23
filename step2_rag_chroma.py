import os
import math
import hashlib
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
import chromadb

# 1. 加载环境变量 & 初始化 DeepSeek 客户端
load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)
MODEL_NAME = os.getenv("CHAT_MODEL", "deepseek-chat")


# 2. 轻量中文向量化函数（不依赖外网下载，生产环境可替换为 bge-m3 Embedding API）
def text_to_vector(text: str, dim: int = 512) -> list[float]:
    vec = [0.0] * dim
    clean = "".join(text.split())
    # 拆成单字 + 双字词组（1-gram + 2-gram）
    tokens = list(clean) + [clean[i : i + 2] for i in range(len(clean) - 1)]
    for tok in tokens:
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


# 3. 读取 PDF 并按固定长度 + 重叠切片
def load_and_split_pdf(pdf_path: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    reader = PdfReader(pdf_path)
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    chunks = []
    start = 0
    while start < len(full_text):
        chunk = full_text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# 4. 初始化本地 Chroma 向量库，并把 PDF 切片存进去
def build_vector_db(pdf_path: str):
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    collection = chroma_client.get_or_create_collection(
        name="xingchen_manual",
        metadata={"hnsw:space": "cosine"},
    )
    # 如果库里还没数据，就读取 PDF 并写入
    if collection.count() == 0:
        print("首次运行，正在解析 PDF 并写入 Chroma 向量库...")
        chunks = load_and_split_pdf(pdf_path)
        collection.upsert(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=[text_to_vector(c) for c in chunks],
        )
        print(f"写入完成！共入库 {len(chunks)} 个文本片段。\n")
    else:
        print(f"已加载本地 Chroma 向量库（共 {collection.count()} 个片段）。\n")
    return collection


# 5. 核心 RAG 问答：先去 Chroma 搜最相关的 3 段，再交给 DeepSeek 回答
def ask_rag(collection, question: str, top_k: int = 3) -> str:
    results = collection.query(
        query_embeddings=[text_to_vector(question)],
        n_results=top_k,
    )
    retrieved_docs = results["documents"][0]
    context = "\n\n---\n\n".join(retrieved_docs)

    system_prompt = (
        "你是星辰科技有限公司的官方智能制度助手。\n"
        "【核心规则】\n"
        "1. 严格基于下方【参考资料】回答，禁止编造资料中未提及的内容。\n"
        "2. 如果参考资料里没有答案，请直接回复：“抱歉，当前员工手册中未找到相关规定。”\n\n"
        f"【参考资料】\n{context}"
    )

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    # 读取上一级目录 D:\CLP_课程\Dify 里的员工手册 PDF
    pdf_file = r"D:\CLP_课程\Dify\python-rag-agent\星辰科技_员工手册与常见制度_2026版.pdf"
    col = build_vector_db(pdf_file)

    print("=== 星辰科技 Python 代码版 RAG 助手（输入 q 退出）===")
    while True:
        q = input("\n你问：").strip()
        if q.lower() in ("q", "quit", "exit"):
            break
        if not q:
            continue
        answer = ask_rag(col, q)
        print(f"\n助手：{answer}")