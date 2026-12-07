# -*- coding: utf-8 -*-
import json
import os

JSON_PATH = "evaluation_results.json"
OUTPUT_TXT = "extracted_texts.txt"

def extract_predictions():
    if not os.path.exists(JSON_PATH):
        print(f"❌ فایل {JSON_PATH} پیدا نشد. اول باید run_pipeline.py را اجرا کنید.")
        return

    # خواندن فایل JSON
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", [])
    if not results:
        print("⚠️ هیچ نتیجه‌ای در فایل وجود ندارد.")
        return

    print("=" * 50)
    print("📝 متن‌های استخراج‌شده توسط مدل (پیش‌بینی‌ها):")
    print("=" * 50)

    # باز کردن یک فایل متنی برای ذخیره خروجی‌ها (اختیاری)
    with open(OUTPUT_TXT, "w", encoding="utf-8") as out_file:
        for item in results:
            file_name = item.get("file", "نامشخص")
            agent_text = item.get("norm_pred_agent", "").strip()
            cust_text = item.get("norm_pred_cust", "").strip()

            # چاپ در ترمینال
            print(f"\n📁 فایل: {file_name}")
            print(f"  👨‍💼 کارشناس (کانال چپ): {agent_text if agent_text else '(خالی)'}")
            print(f"  🙋‍♂️ مشتری (کانال راست): {cust_text if cust_text else '(خالی)'}")
            print("-" * 50)

            # ذخیره در فایل متنی
            out_file.write(f"فایل: {file_name}\n")
            out_file.write(f"کارشناس: {agent_text}\n")
            out_file.write(f"مشتری: {cust_text}\n")
            out_file.write("-" * 30 + "\n")

    print(f"\n✅ نتیجه در فایل {os.path.abspath(OUTPUT_TXT)} هم ذخیره شد.")

if __name__ == "__main__":
    extract_predictions()