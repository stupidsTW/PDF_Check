import os
import sys
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.dom import minidom

# 檔案處理套件
import fitz  # PyMuPDF

# 使用 OpenAI SDK 對接 Gemini
from openai import OpenAI

# ==================== 配置區 (Google Gemini API) ====================
# Google Gemini 的 OpenAI 相容端點
API_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
# 請在此處填入你在 Google AI Studio 申請的 API Key
API_KEY = "API" 

# 使用 Gemini 1.5 Flash (速度快、免費額度高)
MODEL_NAME = "gemini-3-flash-preview"

# Gemini 1.5 Flash 支援極長上下文，這裡放寬限制至 30 萬字
MAX_CHARS = 300000 

# 初始化客戶端
client = OpenAI(base_url=API_BASE, api_key=API_KEY)
# =================================================================

def get_pdf_content(file_path: Path) -> str:
    """提取 PDF 內的所有文字"""
    try:
        doc = fitz.open(file_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        
        if len(text) > MAX_CHARS:
            print(f"⚠️ 警告：內容過長，將截斷至前 {MAX_CHARS} 字。")
            text = text[:MAX_CHARS]
        return text
    except Exception as e:
        print(f"❌ 讀取 PDF 失敗: {e}")
        return ""

def get_ai_matches(pdf_text: str, argument: str, file_name: str):
    """呼叫 Gemini API 進行論述比對"""
    print(f"🚀 正在發送請求至 Google Gemini 處理 {file_name}...")
    
    system_prompt = (
        "你是一個專業的文獻分析助手。請根據提供的 PDF 內容，判斷其中是否包含與使用者的『論述 (argument)』相符或相關的描述。\n"
        "請務必以 JSON 格式回傳結果，格式如下：\n"
        "{\n"
        "  \"matches\": [\n"
        "    { \"quote\": \"原文內容\", \"explanation\": \"為什麼相關\", \"percentage\": 相關程度百分比數字 }\n"
        "  ]\n"
        "}\n"
        "如果找不到相關內容，請回傳空陣列。"
    )
    
    user_prompt = f"論述：{argument}\n\nPDF 內容：\n{pdf_text}"

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            # Gemini 在 OpenAI 接口模式下對 response_format 支持較敏感
            # 建議直接在 Prompt 要求 JSON
            temperature=0.05
        )
        
        # 提取回傳內容
        content = response.choices[0].message.content
        
        # 處理可能的 Markdown 標籤 (Gemini 有時會加上 ```json ... ```)
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
            
        return json.loads(content)
    except Exception as e:
        print(f"❌ API 請求失敗: {e}")
        return None

def save_and_display_xml(data, file_path: Path):
    """將結果轉換為 XML 並儲存"""
    root = ET.Element("analysis_result")
    ET.SubElement(root, "source_file").text = file_path.name
    
    matches_node = ET.SubElement(root, "matches")
    
    matches = data.get("matches", [])
    for match in matches:
        m_node = ET.SubElement(matches_node, "match")
        ET.SubElement(m_node, "quote").text = match.get("quote", "")
        ET.SubElement(m_node, "explanation").text = match.get("explanation", "")
        ET.SubElement(m_node, "percentage").text = str(match.get("percentage", 0))

    # 美化 XML
    xml_str = minidom.parseString(ET.tostring(root, encoding="utf-8")).toprettyxml(indent="  ")

    # 儲存
    xml_path = file_path.with_stem(file_path.stem + "_match").with_suffix(".xml")
    with open(xml_path, "w", encoding="utf-8") as f:
        f.write(xml_str)

    print("\n" + "="*60)
    print("比對結果已生成：")
    print(xml_str)
    print("="*60)
    print(f"💾 檔案已儲存至：{xml_path}")

def main():
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
    else:
        pdf_path = input("請輸入 PDF 檔案路徑：").strip().strip('"')

    base_path = Path(pdf_path)
    if not base_path.exists() or base_path.suffix.lower() != ".pdf":
        print("❌ 無效的 PDF 檔案路徑！")
        return

    argument = input("請輸入要查詢的論述 (argument)：").strip()
    if not argument:
        print("❌ 論述不能為空！")
        return

    content = get_pdf_content(base_path)
    if content:
        result = get_ai_matches(content, argument, base_path.name)
        if result:
            save_and_display_xml(result, base_path)
        else:
            print("☹️ 未能從 AI 取得結果。")

if __name__ == "__main__":
    main()