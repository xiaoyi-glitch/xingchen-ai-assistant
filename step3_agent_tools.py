import os
import json
import math
import hashlib
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)
MODEL_NAME = os.getenv("CHAT_MODEL", "deepseek-chat")

# 连接刚才台阶 2 建好的本地 Chroma 向量库
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="xingchen_manual")


def text_to_vector(text: str, dim: int = 512) -> list[float]:
    vec = [0.0] * dim
    clean = "".join(text.split())
    tokens = list(clean) + [clean[i : i + 2] for i in range(len(clean) - 1)]
    for tok in tokens:
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


# ================= 1. 定义 3 个真实工具函数 =================

def search_company_handbook(query: str) -> str:
    """工具1：查询《星辰科技员工手册》RAG 知识库"""
    if collection.count() == 0:
        return "知识库为空，请先运行 step2_rag_chroma.py。"
    res = collection.query(query_embeddings=[text_to_vector(query)], n_results=3)
    return "\n---\n".join(res["documents"][0])


def calc_travel_budget(city: str, days: int, role: str = "实习生") -> str:
    """工具2：按公司制度精确计算差旅总预算（住宿 + 每日补贴）"""
    tier1 = {"北京", "上海", "广州", "深圳"}
    tier2 = {"杭州", "成都", "南京", "武汉", "福州", "厦门", "苏州"}
    is_manager = "经理" in role or "总监" in role

    if city in tier1:
        hotel_per_night = 750 if is_manager else 500
        allowance_per_day = 120
        level = "一线城市"
    elif city in tier2:
        hotel_per_night = 550 if is_manager else 380
        allowance_per_day = 100
        level = "新一线及省会城市"
    else:
        hotel_per_night = 400 if is_manager else 280
        allowance_per_day = 100
        level = "其他城市"

    nights = max(days, 1)
    total_hotel = hotel_per_night * nights
    total_allowance = allowance_per_day * days
    return json.dumps(
        {
            "城市": city,
            "城市等级": level,
            "职级": role,
            "天数": days,
            "住宿标准(元/晚)": hotel_per_night,
            "住宿小计(元)": total_hotel,
            "补贴标准(元/天)": allowance_per_day,
            "补贴小计(元)": total_allowance,
            "预计总预算(元)": total_hotel + total_allowance,
        },
        ensure_ascii=False,
    )


def query_remaining_leave(employee_name: str) -> str:
    """工具3：模拟查询企业 HR 数据库中员工剩余假期"""
    mock_db = {
        "小明": {"角色": "本科技术实习生", "剩余年假(天)": 0, "剩余调休(天)": 1.5, "本月剩余免责迟到(次)": 2},
        "张三": {"角色": "正式员工", "剩余年假(天)": 5, "剩余调休(天)": 2.0, "本月剩余免责迟到(次)": 1},
        "李经理": {"角色": "部门经理", "剩余年假(天)": 10, "剩余调休(天)": 0.5, "本月剩余免责迟到(次)": 2},
    }
    info = mock_db.get(employee_name)
    if not info:
        return f"未查到员工【{employee_name}】的记录（当前演示库中有：小明、张三、李经理）。"
    return json.dumps({"姓名": employee_name, **info}, ensure_ascii=False)


# 把函数名和真实函数做映射，方便按名字调用
TOOL_MAP = {
    "search_company_handbook": search_company_handbook,
    "calc_travel_budget": calc_travel_budget,
    "query_remaining_leave": query_remaining_leave,
}

# ================= 2. 写给大模型看的「工具说明书」 =================
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_company_handbook",
            "description": "查询星辰科技《员工手册》中的考勤、请假审批、差旅规定、实习生转正、IT报修等制度条款。",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "要查询的问题关键词"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc_travel_budget",
            "description": "根据出差城市、天数和员工职级，精确计算差旅住宿和补贴总预算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "出差城市名称，如 福州、广州"},
                    "days": {"type": "integer", "description": "出差天数"},
                    "role": {"type": "string", "description": "职级，如 实习生、普通员工、经理"},
                },
                "required": ["city", "days", "role"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_remaining_leave",
            "description": "查询指定员工当前的剩余年假、剩余调休和本月剩余免责迟到次数。",
            "parameters": {
                "type": "object",
                "properties": {"employee_name": {"type": "string", "description": "员工姓名，如 小明、张三、李经理"}},
                "required": ["employee_name"],
            },
        },
    },
]


# ================= 3. Agent 核心循环：思考 -> 调工具 -> 总结回答 =================
def run_agent(user_question: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "你是星辰科技智能 Agent 助手。请根据用户问题自主决定是否调用工具（可同时调用多个工具），严格依据工具返回结果作答，禁止编造。",
        },
        {"role": "user", "content": user_question},
    ]

    # 第一轮：让大模型决定要不要调工具
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.1,
        messages=messages,
        tools=TOOLS_SCHEMA,
        tool_choice="auto",
    )
    msg = resp.choices[0].message

    # 如果大模型决定不需要调工具，直接返回
    if not msg.tool_calls:
        return msg.content

    # 把大模型的“调工具请求”加入对话历史
    messages.append(msg.model_dump())

    # 依次执行大模型指定的每一个工具
    for tc in msg.tool_calls:
        func_name = tc.function.name
        func_args = json.loads(tc.function.arguments)
        print(f"  [Agent 自主调用工具] {func_name}({func_args})")
        result = TOOL_MAP[func_name](**func_args)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            }
        )

    # 第二轮：把工具结果喂回给大模型，让它整理最终回答
    final_resp = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.1,
        messages=messages,
    )
    return final_resp.choices[0].message.content


if __name__ == "__main__":
    print("=== 星辰科技 Python 代码版 AI Agent（输入 q 退出）===")
    while True:
        q = input("\n你问：").strip()
        if q.lower() in ("q", "quit", "exit"):
            break
        if not q:
            continue
        ans = run_agent(q)
        print(f"\nAgent 助手：{ans}")