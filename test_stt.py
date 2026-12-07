import requests
import json
import time
import os

url = "http://172.24.11.85:8001/listen"
JSON_PATH = "evaluation_results.json"

def send_extracted_texts():
    if not os.path.exists(JSON_PATH):
        print(f"❌ فایل {JSON_PATH} پیدا نشد! اول run_pipeline.py را اجرا کن.")
        return

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", [])
    if not results:
        print("⚠️ هیچ نتیجه‌ای در فایل JSON نیست.")
        return

    for item in results:
        file_name = item.get("file", "نامشخص")
        
        # 🌟 دقیقاً همین دو خط، فقط این دو فیلد را از کل فایل JSON جدا می‌کند 🌟
        agent_text = item.get("norm_pred_agent", "").strip()
        cust_text = item.get("norm_pred_cust", "").strip()

        if not agent_text and not cust_text:
            print(f"⏭️ فایل {file_name} خالی است، رد شد.")
            continue

        # 🌟 ساخت متن نهایی فقط با استفاده از همان دو فیلد 🌟
        # اگر می‌خواهی بدون عنوان "کارشناس" و "مشتری" برود، خط زیر را تغییر بده
        # final_text_for_llm = f"{agent_text} {cust_text}"
        
        final_text_for_llm = f"{agent_text} {cust_text}"

        # 🌟 این payload فقط شامل متن استخراج شده است، نه کل JSON 🌟
        payload = {
            "text": final_text_for_llm,
            "session_id": file_name
        }

        print(f"\n⏳ ارسال فایل {file_name} به LLM...")
        print(f"📤 متنی که ارسال می‌شود: {final_text_for_llm}")

        try:
            response = requests.post(url, json=payload, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ پاسخ LLM: {result.get('llm_answer')}")
            else:
                print(f"❌ خطای سرور STT/LLM ({response.status_code}): {response.text}")

        except Exception as e:
            print(f"❌ خطای شبکه: {e}")

        time.sleep(2)

if __name__ == "__main__":
    send_extracted_texts()