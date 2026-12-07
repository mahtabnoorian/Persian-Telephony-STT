# -*- coding: utf-8 -*-
import os
import sys
import json
import re
from datetime import date
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, butter, sosfilt
import jiwer
import torch
import librosa
import whisper

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

INPUT_DIR = "dataset_calls"
GROUND_TRUTH_PATH = os.path.join(INPUT_DIR, "ground_truth.json")
REPORT_PATH = "evaluation_report.html"
JSON_REPORT_PATH = "evaluation_results.json"

WHISPER_MODEL_SIZE = "medium"   # پیشنهاد بلندمدت: "large-v3"
INITIAL_PROMPT = ("مکالمه تلفنی پشتیبانی مشتری همراه اول بانک بیمه "
                  "اینترنت بسته پیامک دکل سرور")
MIN_SAMPLES_16K = int(16000 * 0.3)


PERSIAN_NUMBER_WORDS = {
    'صفر': 0, 'یک': 1, 'دو': 2, 'سه': 3, 'چهار': 4,
    'پنج': 5, 'شش': 6, 'هفت': 7, 'هشت': 8, 'نه': 9,
    'ده': 10, 'یازده': 11, 'دوازده': 12, 'سیزده': 13, 'چهارده': 14,
    'پانزده': 15, 'شانزده': 16, 'هفده': 17, 'هجده': 18, 'نوزده': 19,
    'بیست': 20, 'سی': 30, 'چهل': 40, 'پنجاه': 50,
    'شصت': 60, 'هفتاد': 70, 'هشتاد': 80, 'نود': 90,
    'صد': 100, 'یکصد': 100, 'دویست': 200, 'سیصد': 300,
    'چهارصد': 400, 'پانصد': 500, 'ششصد': 600,
    'هفتصد': 700, 'هشتصد': 800, 'نهصد': 900,
    'هزار': 1000, 'میلیون': 1000000, 'میلیارد': 1000000000,
}
MULTIPLIERS = {1000, 1000000, 1000000000}
PUNCT_CHARS = set('،,؛;.؟?!:«»"\'()[]')


def _parse_number_word_seq(words):
    """پارس یک توالی از کلمات عددی فارسی به رشته‌ی رقم."""
    result_parts = []
    current = 0
    has_current = False
    prev_was_vaav = False
    for w in words:
        if w == 'و':
            prev_was_vaav = True
            continue
        if w not in PERSIAN_NUMBER_WORDS:
            prev_was_vaav = False
            continue
        val = PERSIAN_NUMBER_WORDS[w]
        if val in MULTIPLIERS:
            if current == 0:
                current = 1
            current *= val
            has_current = True
        elif prev_was_vaav and has_current:
            current += val
        else:
            if has_current:
                result_parts.append(str(current))
            current = val
            has_current = True
        prev_was_vaav = False
    if has_current:
        result_parts.append(str(current))
    return "".join(result_parts)


def apply_itn(text):
    """تبدیل توالی‌های عددی کلمه‌ای به رقم، با حفظ whitespace بین اعداد مجاور."""
    if not text:
        return text
    tokens = re.split(r'(\s+|[،,؛;.؟?!:«»"\'()\[\]])', text)
    result = []
    buffer = []
    has_any_number = False

    def flush():
        nonlocal has_any_number
        if buffer:
            result.append(_parse_number_word_seq(buffer))
            buffer.clear()
        has_any_number = False

    for tok in tokens:
        if not tok:
            continue
        stripped = tok.strip('،,؛;.؟?!:«»"\'()[]-–—_')
        if stripped in PERSIAN_NUMBER_WORDS:
            has_any_number = True
            buffer.append(stripped)
        elif stripped == 'و' and has_any_number:
            buffer.append(stripped)
        elif stripped == '':
            if any(ch in PUNCT_CHARS for ch in tok):
                if buffer:
                    flush()
                result.append(' ')
            else:
                if not buffer:
                    result.append(tok)
        else:
            if buffer:
                flush()
            result.append(tok)
    flush()
    return ''.join(result)


def normalize_text(text, use_itn=True):
    """نرمال‌سازی جامع فارسی برای نمایش."""
    if not text:
        return ""
    text = text.replace('ي', 'ی').replace('ك', 'ک')
    for p, a in zip("۰۱۲۳۴۵۶۷۸۹", "0123456789"):
        text = text.replace(p, a)
    for p, a in zip("٠١٢٣٤٥٦٧٨٩", "0123456789"):
        text = text.replace(p, a)
    text = text.replace('\u200c', '')                          # ZWNJ حذف
    text = re.sub(r'[\u200b\u200e\u200f\ufeff]', '', text)     # zero-width
    if use_itn:
        text = apply_itn(text)
    text = re.sub(r'[،.؟!؛:«»"\'\-_()\[\]]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def merge_digits_for_eval(text):
    """ادغام ارقام مجاور برای WER: '0 912 234' → '0912234'."""
    return re.sub(r'(?<=\d) +(?=\d)', '', text)


def safe_wer(ref, hyp):
    if not ref:
        return 0.0
    try:
        return jiwer.wer(ref, hyp) if hyp else 1.0
    except Exception:
        return 1.0


def safe_cer(ref, hyp):
    if not ref:
        return 0.0
    try:
        return jiwer.cer(ref, hyp) if hyp else 1.0
    except Exception:
        return 1.0


def has_number(text):
    if not text:
        return False
    if re.search(r'\d', text):
        return True
    tokens = text.split()
    return any(t.strip('،,.؟!') in PERSIAN_NUMBER_WORDS for t in tokens)


def resample_audio(audio_data, orig_sr=8000, target_sr=16000):
    return resample_poly(audio_data, target_sr, orig_sr)


def prepare_audio(audio_16k):
    audio = audio_16k.astype(np.float32)
    if len(audio) == 0:
        return audio
    audio = audio - np.mean(audio)
    sos = butter(4, 60, btype='hp', fs=16000, output='sos')
    audio = sosfilt(sos, audio).astype(np.float32)
    trimmed, _ = librosa.effects.trim(audio, top_db=35)
    if len(trimmed) == 0:
        return trimmed.astype(np.float32)
    peak = np.max(np.abs(trimmed)) + 1e-9
    return ((trimmed / peak) * 0.95).astype(np.float32)


def transcribe_channel(audio_16k, model, initial_prompt):
    if len(audio_16k) < MIN_SAMPLES_16K:
        return ""
    res = model.transcribe(
        audio_16k,
        language="fa",
        task="transcribe",
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        logprob_threshold=-1.0,
        compression_ratio_threshold=2.4,
        temperature=0.0,
        initial_prompt=initial_prompt,
    )
    kept = [s for s in res.get("segments", [])
            if s.get("no_speech_prob", 0.0) < 0.6]
    return " ".join(s.get("text", "").strip() for s in kept).strip()


def html_escape(text):
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def wrap_digits_ltr(text):
    """پیچیدن ارقام در <bdi> برای نمایش LTR داخل متن RTL."""
    if not text:
        return ""
    escaped = html_escape(text)
    return re.sub(
        r'[0-9][0-9\s\-]*[0-9]|[0-9]',
        lambda m: f'<bdi style="unicode-bidi:isolate;">{m.group()}</bdi>',
        escaped
    )


def run():
    print("Loading Ground Truth...")
    if not os.path.exists(GROUND_TRUTH_PATH):
        print("ground_truth.json not found!")
        return

    with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Whisper model ({WHISPER_MODEL_SIZE}) on {device}...")
    model = whisper.load_model(WHISPER_MODEL_SIZE, device=device)

    results = []
    agent_wers, cust_wers, total_wers = [], [], []
    agent_cers, cust_cers, total_cers = [], [], []
    num_wer_all, nonnum_wer_all = [], []
    num_exact_match = []

    for fname, info in gt_data.items():
        fpath = os.path.join(INPUT_DIR, fname)
        if not os.path.exists(fpath):
            continue

        print(f"Processing: {fname}")
        audio, sr = sf.read(fpath)
        ch_agent = audio[:, 0]
        ch_customer = audio[:, 1]

        agent_16k = resample_audio(ch_agent, 8000, 16000).astype(np.float32)
        customer_16k = resample_audio(ch_customer, 8000, 16000).astype(np.float32)
        agent_16k = prepare_audio(agent_16k)
        customer_16k = prepare_audio(customer_16k)

        pred_a = transcribe_channel(agent_16k, model, INITIAL_PROMPT)
        pred_c = transcribe_channel(customer_16k, model, INITIAL_PROMPT)

        ref_a_raw = info.get("agent_transcript", "")
        ref_c_raw = info.get("customer_transcript", "")

        norm_ref_a_disp = normalize_text(ref_a_raw, use_itn=True)
        norm_pred_a_disp = normalize_text(pred_a, use_itn=True)
        norm_ref_c_disp = normalize_text(ref_c_raw, use_itn=True)
        norm_pred_c_disp = normalize_text(pred_c, use_itn=True)

        norm_ref_a = merge_digits_for_eval(norm_ref_a_disp)
        norm_pred_a = merge_digits_for_eval(norm_pred_a_disp)
        norm_ref_c = merge_digits_for_eval(norm_ref_c_disp)
        norm_pred_c = merge_digits_for_eval(norm_pred_c_disp)

        wer_a = safe_wer(norm_ref_a, norm_pred_a)
        wer_c = safe_wer(norm_ref_c, norm_pred_c)
        cer_a = safe_cer(norm_ref_a, norm_pred_a)
        cer_c = safe_cer(norm_ref_c, norm_pred_c)

        full_ref = f"{norm_ref_a} {norm_ref_c}".strip()
        full_pred = f"{norm_pred_a} {norm_pred_c}".strip()
        wer_total = safe_wer(full_ref, full_pred)
        cer_total = safe_cer(full_ref, full_pred)

        is_num = has_number(ref_a_raw) or has_number(ref_c_raw)
        if is_num:
            num_wer_all.append(wer_total)
            ref_digits = re.sub(r'[^\d]', '',
                                normalize_text(ref_a_raw + " " + ref_c_raw, use_itn=True))
            pred_digits = re.sub(r'[^\d]', '',
                                 normalize_text(pred_a + " " + pred_c, use_itn=True))
            if ref_digits:
                num_exact_match.append(1 if ref_digits == pred_digits else 0)
        else:
            nonnum_wer_all.append(wer_total)

        agent_wers.append(wer_a); cust_wers.append(wer_c); total_wers.append(wer_total)
        agent_cers.append(cer_a); cust_cers.append(cer_c); total_cers.append(cer_total)

        if not pred_a and norm_ref_a:
            print(f"  ⚠️  agent: no valid speech ({fname})")
        if not pred_c and norm_ref_c:
            print(f"  ⚠️  customer: no valid speech ({fname})")

        results.append({
            "file": fname,
            "ref_agent": ref_a_raw, "pred_agent": pred_a,
            "norm_ref_agent": norm_ref_a_disp, "norm_pred_agent": norm_pred_a_disp,
            "wer_agent": wer_a, "cer_agent": cer_a,
            "ref_cust": ref_c_raw, "pred_cust": pred_c,
            "norm_ref_cust": norm_ref_c_disp, "norm_pred_cust": norm_pred_c_disp,
            "wer_cust": wer_c, "cer_cust": cer_c,
            "wer_total": wer_total, "cer_total": cer_total,
            "is_number": is_num,
        })

    num_wer_avg = float(np.mean(num_wer_all)) * 100 if num_wer_all else 0.0
    nonnum_wer_avg = float(np.mean(nonnum_wer_all)) * 100 if nonnum_wer_all else 0.0
    num_exact_avg = float(np.mean(num_exact_match)) * 100 if num_exact_match else 0.0

    model_info = (f"Whisper {WHISPER_MODEL_SIZE} · device: {device} · "
                  f"تاریخ: {date.today().isoformat()}")

    # ─────────────────────────────────────────────────────────────
    # ✅ ذخیره خروجی به فرمت JSON (دیتابیس)
    # ─────────────────────────────────────────────────────────────
    final_report = {
        "metadata": {
            "model": WHISPER_MODEL_SIZE,
            "device": device,
            "date": date.today().isoformat(),
            "total_files": len(results),
            "averages": {
                "wer_total": float(np.mean(total_wers)) if total_wers else 0.0,
                "cer_total": float(np.mean(total_cers)) if total_cers else 0.0,
                "wer_agent": float(np.mean(agent_wers)) if agent_wers else 0.0,
                "wer_customer": float(np.mean(cust_wers)) if cust_wers else 0.0,
                "wer_number_files": float(num_wer_avg) / 100 if num_wer_avg else 0.0,
                "wer_non_number_files": float(nonnum_wer_avg) / 100 if nonnum_wer_avg else 0.0,
                "exact_match_digits": float(num_exact_avg) / 100 if num_exact_avg else 0.0,
            }
        },
        "results": results
    }

    with open(JSON_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(final_report, f, ensure_ascii=False, indent=4)
    print(f"\n✅ JSON Database saved to: {os.path.abspath(JSON_REPORT_PATH)}")


    # ─────────────────────────────────────────────────────────────
    # ✅ ساخت گزارش HTML
    # ─────────────────────────────────────────────────────────────
    html_content = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="UTF-8">
<title>گزارش ارزیابی مدل STT تلفنی 8kHz</title>
<style>
    body {{ font-family: Tahoma, sans-serif; background: #f8f9fa; padding: 25px; line-height: 1.6; }}
    h1 {{ color: #2c3e50; text-align: center; margin-bottom: 5px; }}
    h2 {{ color: #2c3e50; margin-top: 30px; border-bottom: 2px solid #2c3e50; padding-bottom: 8px; }}
    .meta {{ text-align: center; color: #666; font-size: 13px; margin-bottom: 20px; }}
    .summary-card {{ background: #fff; border-radius: 8px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin-bottom: 25px; }}
    .stats {{ display: flex; flex-wrap: wrap; justify-content: space-around; gap: 12px; font-size: 16px; font-weight: bold; }}
    .stat-item {{ text-align: center; color: #2980b9; min-width: 130px; }}
    .stat-item small {{ display: block; color: #666; font-weight: normal; font-size: 12px; }}
    .note {{ color: #666; font-size: 12px; margin-top: 15px; background: #f7f9fb; padding: 10px; border-radius: 4px; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin-bottom: 20px; }}
    th, td {{ padding: 12px 15px; border-bottom: 1px solid #eee; text-align: right; vertical-align: top; }}
    th {{ background: #2c3e50; color: #fff; }}
    tr:hover {{ background: #f1f7fe; }}
    .badge {{ display: inline-block; padding: 4px 10px; border-radius: 4px; font-weight: bold; }}
    .good {{ background: #d4edda; color: #155724; }}
    .medium {{ background: #fff3cd; color: #856404; }}
    .bad {{ background: #f8d7da; color: #721c24; }}
    .tag-num {{ background: #e1ecf4; color: #1f4e79; font-size: 10px; padding: 2px 6px; border-radius: 3px; }}
    small {{ color: #888; }}
    .norm-block {{ background: #f7f9fb; padding: 6px 10px; border-radius: 4px; margin: 4px 0; font-size: 13px; color: #333; }}
    bdi {{ font-family: monospace; background: #eef4fb; padding: 1px 3px; border-radius: 2px; }}
</style>
</head>
<body>
    <h1>گزارش ارزیابی و استخراج متن (STT Pipeline)</h1>
    <div class="meta">{model_info}</div>

    <div class="summary-card">
        <h3 style="margin-top:0; color:#2c3e50;">خلاصه کلی</h3>
        <div class="stats">
            <div class="stat-item">{len(results)}<small>فایل تست</small></div>
            <div class="stat-item">{np.mean(total_wers)*100:.1f}%<small>میانگین WER کل</small></div>
            <div class="stat-item">{np.mean(agent_wers)*100:.1f}%<small>WER کارشناس</small></div>
            <div class="stat-item">{np.mean(cust_wers)*100:.1f}%<small>WER مشتری</small></div>
            <div class="stat-item">{np.mean(total_cers)*100:.1f}%<small>میانگین CER کل</small></div>
        </div>
    </div>

    <div class="summary-card">
        <h3 style="margin-top:0; color:#2c3e50;">ارزیابی تفکیکی (عدد / غیرعدد)</h3>
        <div class="stats">
            <div class="stat-item">{len(num_wer_all)}<small>فایل شامل عدد</small></div>
            <div class="stat-item">{num_wer_avg:.1f}%<small>WER فایل‌های عددی</small></div>
            <div class="stat-item">{len(nonnum_wer_all)}<small>فایل بدون عدد</small></div>
            <div class="stat-item">{nonnum_wer_avg:.1f}%<small>WER فایل‌های غیرعددی</small></div>
            <div class="stat-item">{num_exact_avg:.1f}%<small>تطابق کامل دنباله‌ی اعداد</small></div>
        </div>
        <div class="note">
            ⓘ <b>ITN فعال است</b>: اعداد کلمه‌ای در هر دو مرجع و پیش‌بینی به رقم تبدیل می‌شوند.
            WER روی نسخه‌ی <b>ادغام‌شده‌ی ارقام</b> محاسبه می‌شود تا اختلاف گروه‌بندی
            (مثل «0 912» در برابر «0912») به‌عنوان خطا شمرده نشود.
            «تطابق کامل دنباله‌ی اعداد» = تمام رقم‌های استخراج‌شده دقیقاً برابر باشند.
        </div>
    </div>

    <h2>جدول تفصیلی</h2>
    <table>
        <thead>
            <tr>
                <th>فایل</th>
                <th>کارشناس (مرجع / مدل)</th>
                <th>مشتری (مرجع / مدل)</th>
                <th>WER کل</th>
                <th>CER کل</th>
            </tr>
        </thead>
        <tbody>
    """

    for r in results:
        if r['wer_total'] < 0.25:
            badge_cls = "good"
        elif r['wer_total'] < 0.50:
            badge_cls = "medium"
        else:
            badge_cls = "bad"

        def render_side(ref_raw, pred_raw, norm_ref, norm_pred, wer, cer, color):
            empty_hint = '<i style="color:#999;">(خالی — صحبتی تشخیص داده نشد)</i>'
            pred_html = wrap_digits_ltr(pred_raw) if pred_raw else empty_hint
            norm_pred_html = wrap_digits_ltr(norm_pred) if norm_pred else empty_hint
            return f"""
                <b>مرجع:</b> {html_escape(ref_raw)}<br>
                <b style="color:{color};">مدل:</b> {pred_html}<br>
                <div class="norm-block"><b>مرجع نرمال:</b> {wrap_digits_ltr(norm_ref)}</div>
                <div class="norm-block"><b>مدل نرمال:</b> {norm_pred_html}</div>
                <small>WER: {wer*100:.1f}% · CER: {cer*100:.1f}%</small>
            """

        agent_cell = render_side(
            r['ref_agent'], r['pred_agent'],
            r['norm_ref_agent'], r['norm_pred_agent'],
            r['wer_agent'], r['cer_agent'], '#2980b9'
        )
        cust_cell = render_side(
            r['ref_cust'], r['pred_cust'],
            r['norm_ref_cust'], r['norm_pred_cust'],
            r['wer_cust'], r['cer_cust'], '#e67e22'
        )
        num_tag = ' <span class="tag-num">عدد</span>' if r['is_number'] else ''

        html_content += f"""
            <tr>
                <td><strong>{r['file']}</strong>{num_tag}</td>
                <td>{agent_cell}</td>
                <td>{cust_cell}</td>
                <td><span class="badge {badge_cls}">{r['wer_total']*100:.1f}%</span></td>
                <td>{r['cer_total']*100:.1f}%</td>
            </tr>
        """

    html_content += """
        </tbody>
    </table>
</body>
</html>
    """

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)

    print("\nSUCCESS! Processing finished.")
    print(f"HTML Report saved to: {os.path.abspath(REPORT_PATH)}")
    print(f"Number files:    {len(num_wer_all)}  |  avg WER: {num_wer_avg:.1f}%  "
          f"|  exact digit match: {num_exact_avg:.1f}%")
    print(f"Non-number files: {len(nonnum_wer_all)}  |  avg WER: {nonnum_wer_avg:.1f}%")


if __name__ == "__main__":
    run()