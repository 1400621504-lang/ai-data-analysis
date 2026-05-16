import os
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC"]
plt.rcParams["axes.unicode_minus"] = False

# ===== 1. 数据生成 =====
data = pd.DataFrame({
    "日期": pd.date_range("2024-01-01", periods=100, freq="D"),
    "产品": ["A产品", "B产品", "C产品"] * 33 + ["A产品"],
    "销量": [30,45,20,35,50,28,42,55,18,38,48,22,33,52,25,40,60,15,44,36,
             10,65,72,12,58,90,5,80,68,23]*3 + [30,45,20,35,50,28,42,55,18,36],
    "金额": [300,450,200,350,500,280,420,550,180,380,480,220,330,520,250,400,
             600,150,440,360,100,650,720,120,580,900,50,800,680,230]*3 + [300,450,200,350,500,280,420,550,180,360]
})

# 加缺失值用于练习
data.loc[[10,50], "销量"] = None
data.loc[[25,60], "金额"] = None

# ===== 2. 分析函数 =====
def analyze():
    df = data.copy()
    df["销量"] = df["销量"].fillna(df["销量"].median()).astype(int)
    df["金额"] = df["金额"].fillna(df["金额"].median()).astype(int)

    product_sum = df.groupby("产品")[["销量", "金额"]].sum()
    product_mean = df.groupby("产品")["金额"].mean().astype(int)

    df["月份"] = df["日期"].dt.month
    monthly = df.groupby("月份")["销量"].sum()

    # 画图
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    product_sum["销量"].plot(kind="bar", ax=axes[0], color=["#667eea","#764ba2","#5e8bb8"])
    axes[0].set_title("各产品总销量")
    for i, v in enumerate(product_sum["销量"]):
        axes[0].text(i, v + 10, str(v), ha="center")

    product_sum["金额"].plot(kind="pie", ax=axes[1], autopct="%.1f%%", colors=["#667eea","#764ba2","#5e8bb8"])
    axes[1].set_title("各产品金额占比")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig("分析图表.png", dpi=150)
    print("图表已保存: 分析图表.png")

    summary = f"""
数据概览:
- 总销量: {product_sum['销量'].sum()}
- 总金额: {product_sum['金额'].sum()}
- 各产品销量: {dict(product_sum['销量'])}
- 各产品平均金额: {dict(product_mean)}
- 月销量趋势: {dict(monthly)}
"""
    return summary, product_sum, product_mean, monthly

# ===== 3. AI 自然语言查询 =====
def ask_ai(question, context):
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": f"你是数据分析助手。根据以下数据回答问题，简洁专业。\n{context}"},
            {"role": "user", "content": question}
        ],
        temperature=0
    )
    return response.choices[0].message.content

# ===== 主流程 =====
print("=" * 50)
print("AI 数据智能分析系统")
print("=" * 50)

summary, product_sum, product_mean, monthly = analyze()
print(summary)

print("输入问题咨询数据（如：哪个产品卖得最好？/ exit 退出）")
while True:
    q = input("\n你: ").strip()
    if q.lower() in ["exit", "exit()", "q"]:
        print("再见！")
        break
    reply = ask_ai(q, summary)
    print(f"AI: {reply}")
