import os
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC"]
plt.rcParams["axes.unicode_minus"] = False

app = FastAPI()

current_context = ""

def analyze_data(df):
    summary = {}
    df = df.copy()
    summary["行数"] = len(df)
    summary["列名"] = df.columns.tolist()
    summary["缺失值"] = df.isnull().sum().to_dict()

    for col in df.select_dtypes(include=["int64", "float64"]).columns:
        df[col] = df[col].fillna(df[col].median())

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns[:3].tolist()
    if num_cols:
        desc = df[num_cols].describe()
        summary["数值列统计"] = {
            c: {"均值": round(desc[c]["mean"], 1), "最大": round(desc[c]["max"], 1), "最小": round(desc[c]["min"], 1)}
            for c in num_cols
        }

    cat_cols = df.select_dtypes(include=["object"]).columns[:3].tolist()
    if cat_cols:
        for col in cat_cols:
            counts = df[col].value_counts().head(5).to_dict()
            summary[f"{col}分布"] = counts

    if len(num_cols) >= 2:
        plt.figure(figsize=(8, 4))
        for col in num_cols[:2]:
            plt.plot(range(min(len(df), 30)), df[col].head(30), marker="o", markersize=3, label=col)
        plt.legend()
        plt.title("数据趋势")
        plt.tight_layout()
        plt.savefig("static/chart.png", dpi=120)
        plt.close()

    if cat_cols:
        plt.figure(figsize=(6, 6))
        df[cat_cols[0]].value_counts().plot(kind="pie", autopct="%.1f%%")
        plt.title(cat_cols[0])
        plt.ylabel("")
        plt.tight_layout()
        plt.savefig("static/pie.png", dpi=120)
        plt.close()

    return summary

def ask_ai(question, context):
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": f"你是数据分析助手。根据以下数据回答问题。\n{context}"},
            {"role": "user", "content": question}
        ],
        temperature=0,
        stream=True
    )
    return response

def build_ai_context(summary, df=None):
    ctx = f"总行数: {summary.get('行数','')}。列名: {summary.get('列名','')}\n"
    for k, v in summary.items():
        if "分布" in k:
            ctx += f"{k}: {v}\n"
    for col, info in summary.get("数值列统计", {}).items():
        ctx += f"{col}: 均值{info['均值']} 最大{info['最大']} 最小{info['最小']}\n"
    if df is not None:
        # 前10行数据预览
        ctx += f"\n数据预览(前10行):\n{df.head(10).to_string()}\n"
    return ctx

def render_page(stats_html="", chart="", pie="", message=""):
    stats_section = ""
    if stats_html:
        stats_section = f"""
        <div class="card">
            <div class="card-title">数据概览</div>
            <div class="stats-grid">{stats_html}</div>
            <div class="charts">{chart}{pie}</div>
        </div>
        <div class="card">
            <div class="card-title">智能问答</div>
            <div class="chat-box" id="chat"><div style="text-align:center;color:#aaa;padding:40px;">基于分析结果提问</div></div>
            <div class="input-row">
                <input type="text" id="qinput" placeholder="输入问题...">
                <button class="btn" onclick="askAI()">发送</button>
            </div>
        </div>
        <script>
        async function askAI() {{
            const i = document.getElementById('qinput'), q = i.value.trim();
            if(!q) return; i.value = '';
            const c = document.getElementById('chat');
            const w = c.querySelector('div'); if(w) w.remove();
            const id = 'm'+Date.now();
            c.innerHTML += '<div class="msg user"><div class="msg-bubble">'+q+'</div></div>';
            c.innerHTML += '<div class="msg ai" id="'+id+'"><div class="msg-bubble" style="color:#aaa;">...</div></div>';
            c.scrollTop = c.scrollHeight;
            const r = await fetch('/ask', {{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{question:q}})}});
            const rd = r.body.getReader(); const dc = new TextDecoder(); let b = '';
            while(true){{ const {{done,value}} = await rd.read(); if(done) break; b += dc.decode(value);
                const e = document.getElementById(id); if(e) e.innerHTML = '<div class="msg-bubble">'+b.replace(/\\n/g,'<br>')+'</div>';
                c.scrollTop = c.scrollHeight; }}
        }}
        </script>
        """

    msg_html = ""
    if message:
        msg_html = f'<div style="font-size:13px;margin-top:12px;padding:10px 16px;border-radius:10px;background:rgba(46,125,50,0.06);color:#2e7d32;">{message}</div>'

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI 数据分析</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', sans-serif; background: #f5f5f7; min-height: 100vh; }}
.nav {{ position: fixed; top: 0; left: 0; right: 0; z-index: 100; padding: 18px 48px; background: rgba(255,255,255,0.85); backdrop-filter: blur(20px); border-bottom: 1px solid rgba(0,0,0,0.05); display: flex; justify-content: space-between; align-items: center; }}
.nav-logo {{ font-size: 18px; font-weight: 600; color: #1d1d1f; }}
.main {{ max-width: 960px; margin: 0 auto; padding: 100px 32px 60px; }}
.hero {{ text-align: center; padding: 40px 0 48px; }}
.hero h1 {{ font-size: 40px; font-weight: 700; letter-spacing: -0.8px; color: #1d1d1f; margin-bottom: 8px; }}
.hero p {{ font-size: 17px; color: #86868b; }}
.card {{ background: #fff; border-radius: 20px; padding: 36px 40px; margin-bottom: 20px; border: 1px solid rgba(0,0,0,0.06); box-shadow: 0 2px 12px rgba(0,0,0,0.04); }}
.card-title {{ font-size: 11px; font-weight: 600; color: #86868b; letter-spacing: 1.5px; text-transform: uppercase; margin-bottom: 16px; }}
form {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }}
form input[type=file] {{ flex: 1; min-width: 180px; padding: 14px 18px; border: 1.5px dashed #d2d2d7; border-radius: 14px; font-size: 14px; background: rgba(245,245,247,0.5); cursor: pointer; font-family: inherit; }}
.btn {{ padding: 12px 28px; border: none; border-radius: 12px; font-size: 14px; font-weight: 500; cursor: pointer; background: #5e8bb8; color: white; transition: all 0.2s; font-family: inherit; }}
.btn:hover {{ background: #4d7aa7; }}
.stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 16px; }}
.stat-item {{ background: #f5f5f7; padding: 16px; border-radius: 12px; text-align: center; }}
.stat-num {{ font-size: 28px; font-weight: 700; color: #1d1d1f; }}
.stat-label {{ font-size: 12px; color: #86868b; margin-top: 4px; }}
.charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
.charts img {{ width: 100%; border-radius: 12px; }}
.chat-box {{ height: 350px; overflow-y: auto; padding: 4px 0; }}
.msg {{ margin: 16px 0; display: flex; flex-direction: column; animation: fadeIn 0.4s ease forwards; }}
@keyframes fadeIn {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
.msg.user {{ align-items: flex-end; }}
.msg-bubble {{ max-width: 72%; padding: 14px 20px; border-radius: 18px; line-height: 1.6; font-size: 14px; }}
.msg.user .msg-bubble {{ background: #5e8bb8; color: white; border-bottom-right-radius: 6px; }}
.msg.ai .msg-bubble {{ background: #f0f0f0; color: #1d1d1f; border-bottom-left-radius: 6px; }}
.input-row {{ display: flex; gap: 10px; padding-top: 16px; border-top: 1px solid rgba(0,0,0,0.04); }}
.input-row input {{ flex: 1; padding: 16px 20px; border: 1.5px solid #e8e8ed; border-radius: 14px; font-size: 15px; outline: none; background: rgba(245,245,247,0.5); font-family: inherit; }}
.input-row input:focus {{ border-color: #5e8bb8; }}
@media (max-width: 640px) {{ .main {{ padding: 80px 16px 40px; }} .nav {{ padding: 14px 20px; }} .card {{ padding: 24px 20px; }} .charts {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<nav class="nav"><div class="nav-logo">AI 数据分析</div></nav>
<div class="main">
  <div class="hero"><h1>AI 数据智能分析</h1><p>上传 CSV 文件，自动分析并支持自然语言查询</p></div>
  <div class="card">
    <div class="card-title">上传数据</div>
    <form action="/upload" method="post" enctype="multipart/form-data">
      <input type="file" name="file" accept=".csv,.xlsx">
      <button type="submit" class="btn">上传分析</button>
    </form>
    {msg_html}
  </div>
  {stats_section}
</div>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
async def root():
    # 生成示例数据
    if not os.path.exists("static/chart.png"):
        sample = pd.DataFrame({
            "产品": ["A产品","B产品","C产品","A产品","B产品","C产品","A产品","B产品"],
            "区域": ["华东","华南","华北","华南","华东","华南","华北","华东"],
            "销量": [120, 90, 60, 150, 200, 80, 110, 130],
            "金额": [3600, 2700, 1800, 4500, 6000, 2400, 3300, 3900]
        })
        summary = analyze_data(sample)
        global current_context
        current_context = build_ai_context(summary, sample)

        stats_parts = [f'<div class="stat-item"><div class="stat-num">{summary["行数"]}</div><div class="stat-label">数据行数</div></div>']
        for col, info in summary.get("数值列统计", {}).items():
            stats_parts.append(f'<div class="stat-item"><div class="stat-num">{info["均值"]}</div><div class="stat-label">{col}均值</div></div>')
            stats_parts.append(f'<div class="stat-item"><div class="stat-num">{info["最大"]}</div><div class="stat-label">{col}最大</div></div>')
        chart_img = '<img src="/static/chart.png">' if os.path.exists("static/chart.png") else ""
        pie_img = '<img src="/static/pie.png">' if os.path.exists("static/pie.png") else ""

        return render_page(
            stats_html="".join(stats_parts),
            chart=chart_img, pie=pie_img,
            message=f"示例数据已加载 ({summary['行数']} 条)"
        )
    return render_page()

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    global current_context
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("static", exist_ok=True)

    content = await file.read()
    with open(f"uploads/{file.filename}", "wb") as f:
        f.write(content)

    try:
        if file.filename.endswith(".xlsx"):
            df = pd.read_excel(f"uploads/{file.filename}")
        else:
            df = pd.read_csv(f"uploads/{file.filename}")
    except Exception as e:
        return HTMLResponse(f"<h2>文件读取失败: {e}</h2>")

    try:
        summary = analyze_data(df)
    except Exception as e:
        return HTMLResponse(f"<h2>分析失败: {e}</h2>")

    current_context = build_ai_context(summary, df)

    stats_parts = [f'<div class="stat-item"><div class="stat-num">{summary["行数"]}</div><div class="stat-label">数据行数</div></div>']
    for col, info in summary.get("数值列统计", {}).items():
        stats_parts.append(f'<div class="stat-item"><div class="stat-num">{info["均值"]}</div><div class="stat-label">{col}均值</div></div>')
        stats_parts.append(f'<div class="stat-item"><div class="stat-num">{info["最大"]}</div><div class="stat-label">{col}最大</div></div>')

    chart_img = ""
    pie_img = ""
    try:
        if os.path.exists("static/chart.png"):
            chart_img = '<img src="/static/chart.png">'
        if os.path.exists("static/pie.png"):
            pie_img = '<img src="/static/pie.png">'
    except:
        pass

    return HTMLResponse(render_page(
        stats_html="".join(stats_parts),
        chart=chart_img,
        pie=pie_img,
        message=f"已分析 {summary['行数']} 条数据"
    ))


@app.post("/ask")
async def ask(data: dict):
    if not current_context:
        return HTMLResponse("<p style='color:#c62828;padding:10px;'>请先刷新页面加载数据</p>")
    async def generate():
        for chunk in ask_ai(data["question"], current_context):
            yield chunk.choices[0].delta.content or ""
    return StreamingResponse(generate(), media_type="text/plain")

app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
