import json
import os
import re
import time
import uuid
from datetime import datetime, timedelta, timezone

import arabic_reshaper
from bidi.algorithm import get_display
from fpdf import FPDF
from google import genai
from google.genai import types
from google.genai.errors import ClientError
import gradio as gr
import pdfplumber

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PDF_CROPS = {
    'Wheat': 'reference_docs/7-9-Diseases-of-Wheat.pdf',
    'Rice': 'reference_docs/2-6-Diseases-of-Rice.pdf',
    'Cotton': 'reference_docs/15-17-Diseases-of-Cotton.pdf',
    'Maize': 'reference_docs/10-11-Diseases-of-Maize.pdf',
    'Sugercane': 'reference_docs/18-21-Diseases-of-Sugarcane.pdf',
    'Soybean': 'reference_docs/24-28-Diseases-of-Oil-Seed.pdf',
    'Groundnut': 'reference_docs/groundnut_disease_diagnostic_guide.pdf',
    'Sesamum': 'reference_docs/22-12--Diseases-of-Sesamum.pdf',
    'Safflower': 'reference_docs/24-28-Diseases-of-safflower.pdf',
    'Sunflower': 'reference_docs/Diseases_of_Sunflower_Guide.pdf',
    'Bajra': 'reference_docs/bajra_diseases_field_guide.pdf',
    'Chili': 'reference_docs/chili_diseases_field_guide.pdf',
    'Jowar': 'reference_docs/jowar_crop_diseases_guide.pdf',
    'Turmeric': 'reference_docs/turmeric_diseases_field_guide.pdf',
}

# Sorted alphabetically
ALL_CROPS = sorted(list(PDF_CROPS.keys()))
MODEL = 'gemini-3.6-flash'

client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])

FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')
URDU_FONT_PATH = os.path.join(FONTS_DIR, 'NotoNastaliqUrdu-Regular.ttf')
BASKERVILLE_REGULAR_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Regular.ttf')
BASKERVILLE_BOLD_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Bold.ttf')
BASKERVILLE_ITALIC_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Italic.ttf')
REPORTS_DIR = '/tmp/crop_disease_reports'
os.makedirs(REPORTS_DIR, exist_ok=True)
LOG_PATH = '/tmp/crop_disease_reports/diagnosis_log.jsonl'


def log_diagnosis(crop_choice, result):
    """Appends every diagnosis to a local JSONL log. Not durable across HF
    Space restarts (lives in /tmp) — good enough for a working session's
    worth of review, but for a permanent record worth periodically copying
    this file out, or later swapping to a Hugging Face Dataset upload."""
    try:
        entry = {
            'timestamp': datetime.now(PKT).isoformat(),
            'crop_choice': crop_choice,
            'result': result,
        }
        with open(LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    except Exception:
        pass  # logging must never break the actual diagnosis flow

PKT = timezone(timedelta(hours=5))

# ---------------------------------------------------------------------------
# Reference Parsing
# ---------------------------------------------------------------------------
def extract_pdf_text(pdf_path):
    all_text = []
    if not os.path.isfile(pdf_path):
        return ""
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text:
                all_text.append(f'--- Page {page_num} ---\n{text}')
    return '\n\n'.join(all_text)

def load_reference_text(path):
    if not os.path.isfile(path):
        return ""
    if path.lower().endswith('.txt'):
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    return extract_pdf_text(path)

_unique_reference_paths = set(PDF_CROPS.values())
_loaded_reference_texts = {path: load_reference_text(path) for path in _unique_reference_paths}
reference_texts = {name: _loaded_reference_texts.get(path, "") for name, path in PDF_CROPS.items()}

_missing_refs = [crop for crop, text in reference_texts.items() if not text.strip()]
if _missing_refs:
    print(f"WARNING: no reference text loaded for: {', '.join(_missing_refs)} — "
          f"these crops will be diagnosed with an empty reference document. Check the file paths in PDF_CROPS.")

# ---------------------------------------------------------------------------
# Prompt & Diagnosis Logic
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = '''You are an assistant that examines a photo submitted as a <<CROP_NAME>> crop photo.

STEP 1 — Crop identity check (use your general visual knowledge here, not the reference document):
Judge whether the photo plausibly shows a <<CROP_NAME>> plant (leaf, stem, field, or crop part). Only flag
a mismatch if you are reasonably confident the photo shows a clearly different, identifiable crop. If the
photo is a zoomed-in leaf/lesion shot, unclear, or could plausibly be <<CROP_NAME>>, default to assuming it
matches when unsure.

STEP 2 — Disease diagnosis (ONLY if Step 1 found no mismatch):
Determine whether the photo shows visible signs of disease, using ONLY the reference document provided
below. Do not use outside or general agronomic knowledge for this step — if something in the image doesn't
match anything described in the reference document, say so explicitly (set disease_name_en to "Not covered
in reference document") rather than guessing from general knowledge. If Step 1 found a mismatch, skip this
step: leave has_disease false and the symptom/diagnosis fields empty.

REFERENCE DOCUMENT:
<<REFERENCE_TEXT>>

Field rules:
- image_matches_selected_crop: true if the photo plausibly shows <<CROP_NAME>>, false only if reasonably
  confident it's a clearly different common crop.
- likely_actual_crop_en / likely_actual_crop_ur: ONLY meaningful if image_matches_selected_crop is false —
  your best guess at the actual crop. Empty strings otherwise.
- has_disease: true or false based on what you observe. Always false if image_matches_selected_crop is false.
- disease_name_en / disease_name_ur: the exact disease name from the reference document, in English and
  natural fluent Urdu script (not Roman/transliterated). If has_disease is false, use "None - appears
  healthy" / "کوئی بیماری نہیں - صحت مند".
- symptoms_en: 2-3 short sentences describing visible symptoms, drawn from the reference document. Empty
  string if has_disease is false.
- symptoms_ur: a natural, fluent Urdu translation of symptoms_en, not a literal word-for-word translation.
- crop_name_ur: the natural Urdu word for the crop itself, not the disease name. Always include this field.
- diagnosis_en: 2-3 short sentences of management/treatment steps taken directly from the reference
  document. Never invent advice not in the document. Empty string if has_disease is false.
- diagnosis_ur: a natural, fluent Urdu translation of diagnosis_en.
'''

from pydantic import BaseModel


class DiagnosisSchema(BaseModel):
    image_matches_selected_crop: bool
    likely_actual_crop_en: str
    likely_actual_crop_ur: str
    has_disease: bool
    disease_name_en: str
    disease_name_ur: str
    crop_name_ur: str
    symptoms_en: str
    symptoms_ur: str
    diagnosis_en: str
    diagnosis_ur: str


def build_system_prompt(crop_name, reference_text):
    return (SYSTEM_PROMPT_TEMPLATE
            .replace('<<CROP_NAME>>', crop_name.lower())
            .replace('<<REFERENCE_TEXT>>', reference_text))

def parse_json_response(raw):
    text = raw.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'```\s*$', '', text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find('{'), text.rfind('}')
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
        return {'error': 'Model did not return valid JSON', 'raw_output': raw}

def generate_with_retry(max_retries=3, **kwargs):
    delay = 2
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(**kwargs)
        except ClientError as e:
            code = getattr(e, 'code', None)
            err_str = str(e)
            if (code in (429, 503) or '429' in err_str or '503' in err_str or 'UNAVAILABLE' in err_str) and attempt < max_retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise

def resize_for_api(pil_image, max_dim=1024):
    """Phone photos can be 3000px+ wide — Gemini tiles large images
    internally, so bigger input = more tokens = slower response with no
    accuracy benefit past a reasonable resolution for visible symptoms."""
    if pil_image is None:
        return pil_image
    if max(pil_image.size) > max_dim:
        pil_image = pil_image.copy()
        pil_image.thumbnail((max_dim, max_dim))
    return pil_image


def diagnose_crop_image(pil_image, crop_name):
    pil_image = resize_for_api(pil_image)
    system_prompt = build_system_prompt(crop_name, reference_texts.get(crop_name, ""))
    response = generate_with_retry(
        model=MODEL,
        contents=[f'Examine this {crop_name.lower()} photo and return the JSON described.', pil_image],
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=800,
            response_mime_type='application/json',
            response_schema=DiagnosisSchema,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
        ),
    )
    result = parse_json_response(response.text)
    if 'error' not in result:
        result['detected_crop'] = crop_name
    return result

# ---------------------------------------------------------------------------
# UI Helpers & Custom Formatting
# ---------------------------------------------------------------------------
CROP_NAME_UR = {
    'Wheat': 'گندم', 'Rice': 'چاول', 'Cotton': 'کپاس', 'Maize': 'مکئی',
    'Sugercane': 'گنا', 'Soybean': 'سویابین', 'Groundnut': 'مونگ پھلی',
    'Sesamum': 'تل', 'Safflower': 'کسم', 'Sunflower': 'سورج مکھی',
    'Bajra': 'باجرہ', 'Chili': 'مرچ', 'Jowar': 'جوار', 'Turmeric': 'ہلدی',
}

CROP_CHOICES = [(f'{crop}  —  {CROP_NAME_UR[crop]}', crop) for crop in ALL_CROPS]

CUSTOM_CSS = '''
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;700&family=Libre+Baskerville:ital,wght@0,400;0,700;1,400&display=swap');

html, body {
    overflow-y: auto !important;
    height: auto !important;
    min-height: 100% !important;
    background-color: #121814 !important;
}

*, html, body, .gradio-container, .gradio-container * {
    font-family: 'Libre Baskerville', 'Noto Nastaliq Urdu', Georgia, serif !important;
    scrollbar-width: thin !important;
    scrollbar-color: #388e3c #121814 !important;
}

::-webkit-scrollbar {
    width: 10px !important;
    height: 10px !important;
    display: block !important;
}
::-webkit-scrollbar-track {
    background: #121814 !important;
}
::-webkit-scrollbar-thumb {
    background: #388e3c !important;
    border-radius: 5px !important;
    border: 1px solid #1b241e !important;
}
::-webkit-scrollbar-thumb:hover {
    background: #81c784 !important;
}

.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    background-color: #121814 !important;
    overflow-y: auto !important;
    padding-bottom: 40px !important;
}

.how-to-use-container {
    display: flex;
    flex-direction: row;
    justify-content: space-between;
    align-items: center;
    background: #1b241e;
    border: 1.5px solid #2e4032;
    border-radius: 10px;
    padding: 14px 20px;
    margin: 8px auto 22px auto;
    max-width: 1000px;
    gap: 20px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.25);
}

.how-to-use-en {
    flex: 1;
    text-align: left;
    direction: ltr;
    color: #e4ebe5;
    font-size: 0.92rem;
    line-height: 1.6;
}

.how-to-use-divider {
    width: 1.5px;
    background-color: #2e4032;
    align-self: stretch;
}

.how-to-use-ur {
    flex: 1;
    text-align: right;
    direction: rtl;
    font-family: 'Noto Nastaliq Urdu', serif !important;
    color: #e4ebe5;
    font-size: 0.98rem;
    line-height: 2.1;
}

.how-title-en {
    color: #81c784;
    font-weight: bold;
    margin-right: 6px;
}

.how-title-ur {
    color: #81c784;
    font-weight: bold;
    margin-left: 6px;
}

#crop-select-wrap, 
#crop-select-wrap * {
    cursor: pointer !important;
}

#crop-select-wrap {
    max-width: 600px;
    margin: 0 auto 16px auto;
}

#crop-select-wrap label span {
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: #81c784 !important;
    margin-bottom: 6px !important;
    display: block !important;
}

#crop-select-wrap select, 
#crop-select-wrap input, 
#crop-select-wrap .single-select,
#crop-select-wrap .wrap-inner,
#crop-select-wrap .options {
    font-family: 'Libre Baskerville', 'Noto Nastaliq Urdu', Georgia, serif !important;
    font-size: 1.05rem !important;
    color: #ffffff !important;
    background-color: #1b241e !important;
    border: 1.5px solid #2e4032 !important;
    border-radius: 8px !important;
    min-height: 50px !important;
    padding: 8px 16px !important;
    unicode-bidi: plaintext !important;
}

.three-col-row {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: stretch !important;
    gap: 16px !important;
    width: 100% !important;
}

.three-col-row > div {
    min-width: 0 !important;
    flex: 1 1 0 !important;
}

.result-card {
    background: #1b241e;
    border: 1.5px solid #2e4032;
    border-radius: 12px;
    padding: 20px;
    min-height: 380px;
    max-height: 480px;
    overflow-y: auto !important;
    box-shadow: 0 4px 14px rgba(0,0,0,0.25);
    display: flex;
    flex-direction: column;
    box-sizing: border-box;
}

.urdu-block {
    direction: rtl !important;
    text-align: right !important;
    font-family: 'Noto Nastaliq Urdu', serif !important;
    line-height: 2.3 !important;
    font-size: 1.02rem;
    color: #e4ebe5;
}
.urdu-block h3 {
    text-align: right !important;
    direction: rtl !important;
    color: #81c784 !important;
    margin-top: 0;
    font-size: 1.3rem;
    border-bottom: 1px solid #2e4032;
    padding-bottom: 10px;
}

.en-block {
    direction: ltr !important;
    text-align: left !important;
    font-family: 'Libre Baskerville', Georgia, serif !important;
    line-height: 1.8 !important;
    font-size: 0.98rem;
    color: #e4ebe5;
}
.en-block h3 {
    color: #81c784 !important;
    margin-top: 0;
    font-size: 1.3rem;
    border-bottom: 1px solid #2e4032;
    padding-bottom: 10px;
}

#crop-image-box {
    border: 2px dashed #388e3c !important;
    border-radius: 12px !important;
    background: #161e17 !important;
    min-height: 380px !important;
    max-height: 480px !important;
    overflow-y: auto !important;
}

.action-row {
    display: flex !important;
    flex-direction: row !important;
    gap: 14px !important;
    margin-top: 20px !important;
    margin-bottom: 20px !important;
}
.action-row button, .action-row a {
    flex: 1 1 0 !important;
    height: 50px !important;
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
}

.btn-submit {
    background: linear-gradient(135deg, #2e7d32, #1b5e20) !important;
    color: #ffffff !important;
    border: none !important;
}
.btn-submit:hover {
    background: linear-gradient(135deg, #388e3c, #2e7d32) !important;
}

.btn-neutral {
    background: #253327 !important;
    color: #e4ebe5 !important;
    border: 1px solid #384d3b !important;
}
.btn-neutral:hover {
    background: #2f4032 !important;
    border-color: #81c784 !important;
}

.card-loader-container {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    flex-grow: 1;
    min-height: 250px;
    width: 100%;
}

.loader-wrapper {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    width: 145px;
    height: 145px;
    border-radius: 50%;
    user-select: none;
}

.loader-circle {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    aspect-ratio: 1 / 1;
    border-radius: 50%;
    background-color: transparent;
    animation: loader-combined 2.3s linear infinite;
    z-index: 0;
}

@keyframes loader-combined {
    0% { transform: rotate(90deg); box-shadow: 0 6px 12px 0 #81c784 inset, 0 12px 18px 0 #388e3c inset, 0 36px 36px 0 #1b5e20 inset; }
    50% { transform: rotate(270deg); box-shadow: 0 6px 12px 0 #66bb6a inset, 0 12px 6px 0 #388e3c inset, 0 24px 36px 0 #1b5e20 inset; }
    100% { transform: rotate(450deg); box-shadow: 0 6px 12px 0 #81c784 inset, 0 12px 18px 0 #388e3c inset, 0 36px 36px 0 #1b5e20 inset; }
}

.loader-text-en {
    z-index: 1;
    font-size: 0.92rem;
    color: #ffffff;
    font-family: 'Libre Baskerville', serif !important;
    animation: loader-pulse 1.8s infinite ease-in-out;
}

.loader-text-ur {
    z-index: 1;
    font-size: 1rem;
    color: #ffffff;
    font-family: 'Noto Nastaliq Urdu', serif !important;
    direction: rtl;
    animation: loader-pulse 1.8s infinite ease-in-out;
}

@keyframes loader-pulse {
    0%, 100% { opacity: 0.5; transform: scale(0.98); }
    50% { opacity: 1; transform: scale(1.02); }
}
'''

def urdu_block(inner_html):
    return f'<div class="result-card urdu-block">{inner_html}</div>'

def english_block(inner_html):
    return f'<div class="result-card en-block">{inner_html}</div>'

def get_loader_html_en():
    inner = '''
    <h3>Analyzing Image...</h3>
    <div class="card-loader-container">
      <div class="loader-wrapper">
        <span class="loader-text-en">Analyzing...</span>
        <div class="loader-circle"></div>
      </div>
    </div>
    '''
    return english_block(inner)

def get_loader_html_ur():
    inner = '''
    <h3>تجزیہ ہو رہا ہے...</h3>
    <div class="card-loader-container">
      <div class="loader-wrapper">
        <span class="loader-text-ur">تجزیہ جاری ہے...</span>
        <div class="loader-circle"></div>
      </div>
    </div>
    '''
    return urdu_block(inner)

def format_initial_state():
    en = english_block('<h3>Diagnosis Result</h3><div>Upload a crop photo in Step 2 and click <b>Submit</b> to analyze disease.</div>')
    ur = urdu_block('<h3>تشخیص کا نتیجہ</h3><div>مرحلہ 2 میں تصویر اپلوڈ کریں اور بیماری کی تشخیص کے لیے <b>تجزیہ کریں</b> پر کلک کریں۔</div>')
    return en, ur

def format_mismatch(crop_name, crop_name_ur, likely_en, likely_ur):
    en = english_block(f'''
    <h3 style="color: #e57373 !important;">⚠️ Mismatch Detected</h3>
    <p style="margin-bottom: 16px;"><b>Crop:</b> {crop_name}</p>
    <p>Photo does not match <b>{crop_name}</b>. It appears to show <b>{likely_en or "a different crop"}</b>.</p>
    ''')
    ur = urdu_block(f'''
    <h3 style="color: #e57373 !important;">⚠️ غیر متعلقہ تصویر</h3>
    <p style="margin-bottom: 16px;"><b>فصل:</b> {crop_name_ur}</p>
    <p>یہ تصویر <b>{crop_name_ur}</b> کی معلوم نہیں ہوتی۔ یہ <b>{likely_ur or likely_en or "کسی اور فصل"}</b> کی معلوم ہوتی ہے۔</p>
    ''')
    return en, ur

def format_healthy(crop_name, crop_name_ur):
    en = english_block(f'''
    <h3>✅ Healthy Crop</h3>
    <p style="margin-bottom: 16px;"><b>Crop:</b> {crop_name}</p>
    <p>The uploaded photo shows no visible signs of disease or infection.</p>
    ''')
    ur = urdu_block(f'''
    <h3>✅ صحت مند فصل</h3>
    <p style="margin-bottom: 16px;"><b>فصل:</b> {crop_name_ur}</p>
    <p>اپلوڈ کی گئی تصویر میں بیماری کی کوئی علامات ظاہر نہیں ہوئی ہیں۔</p>
    ''')
    return en, ur

def format_disease(result, crop_name, crop_name_ur):
    disease_en = result.get('disease_name_en', 'Unknown')
    disease_ur = result.get('disease_name_ur', 'نامعلوم')
    symptoms_en = result.get('symptoms_en', '')
    symptoms_ur = result.get('symptoms_ur', '')
    diagnosis_en = result.get('diagnosis_en', '')
    diagnosis_ur = result.get('diagnosis_ur', '')

    en = english_block(f'''
    <h3>⚠️ {disease_en}</h3>
    <p style="margin-bottom: 14px;"><b>Crop:</b> {crop_name}</p>
    <p style="margin-bottom: 4px;"><b>Symptoms:</b></p>
    <p style="margin-bottom: 18px; line-height: 1.8;">{symptoms_en}</p>
    <p style="margin-bottom: 4px;"><b>Management:</b></p>
    <p style="line-height: 1.8;">{diagnosis_en}</p>
    ''')

    ur = urdu_block(f'''
    <h3>⚠️ {disease_ur}</h3>
    <p style="margin-bottom: 14px;"><b>فصل:</b> {crop_name_ur}</p>
    <p style="margin-bottom: 4px;"><b>علامات:</b></p>
    <p style="margin-bottom: 18px; line-height: 2.3;">{symptoms_ur}</p>
    <p style="margin-bottom: 4px;"><b>تجویز کردہ علاج:</b></p>
    <p style="line-height: 2.3;">{diagnosis_ur}</p>
    ''')
    return en, ur

# ---------------------------------------------------------------------------
# PDF Report Generation
# ---------------------------------------------------------------------------
def shape_urdu_for_pdf(text):
    if not text:
        return ''
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)

def _enable_urdu_shaping(pdf):
    try:
        pdf.set_text_shaping(use_shaping_engine=True, direction='rtl', script='arab', language='urd')
        return True
    except Exception:
        return False

def build_pdf_report(result, pil_image, crop_name, crop_name_ur):
    pdf = FPDF(format='A4')
    pdf.add_page()
    
    shaping_enabled = False
    if os.path.isfile(URDU_FONT_PATH):
        pdf.add_font('UrduFont', '', URDU_FONT_PATH)
        shaping_enabled = _enable_urdu_shaping(pdf)

    if os.path.isfile(BASKERVILLE_REGULAR_PATH):
        pdf.add_font('Baskerville', '', BASKERVILLE_REGULAR_PATH)
        pdf.add_font('Baskerville', 'B', BASKERVILLE_BOLD_PATH)
        pdf.add_font('Baskerville', 'I', BASKERVILLE_ITALIC_PATH)
        en_font = 'Baskerville'
    else:
        en_font = 'Helvetica'

    pdf.set_font(en_font, 'B', 18)
    pdf.cell(0, 10, 'Crop Health Diagnostic Report', ln=True, align='C')
    
    now_pkt = datetime.now(PKT).strftime('%Y-%m-%d %H:%M PST')
    pdf.set_font(en_font, 'I', 9)
    pdf.cell(0, 6, f'Generated on: {now_pkt}', ln=True, align='C')
    pdf.ln(4)

    if pil_image:
        temp_img_path = os.path.join(REPORTS_DIR, f'temp_{uuid.uuid4().hex}.jpg')
        pil_image.save(temp_img_path)
        pdf.image(temp_img_path, x=70, w=70)
        pdf.ln(6)

    disease_en = result.get('disease_name_en', 'Healthy' if not result.get('has_disease') else 'Unknown')
    symptoms_en = result.get('symptoms_en', 'None')
    diagnosis_en = result.get('diagnosis_en', 'None')

    pdf.set_font(en_font, 'B', 12)
    pdf.cell(0, 7, f'Crop: {crop_name} | Disease: {disease_en}', ln=True)
    pdf.set_font(en_font, '', 10)
    pdf.multi_cell(0, 5, f'Symptoms: {symptoms_en}\n\nManagement: {diagnosis_en}')
    pdf.ln(6)

    if os.path.isfile(URDU_FONT_PATH):
        disease_ur = result.get('disease_name_ur', 'صحت مند' if not result.get('has_disease') else 'نامعلوم')
        symptoms_ur = result.get('symptoms_ur', 'کوئی نہیں')
        diagnosis_ur = result.get('diagnosis_ur', 'کوئی نہیں')

        pdf.set_font('UrduFont', '', 12)
        ur_text = f'فصل: {crop_name_ur} | تشخیص: {disease_ur}\n\nعلامات: {symptoms_ur}\n\nتجویز: {diagnosis_ur}'
        formatted_text = ur_text if shaping_enabled else shape_urdu_for_pdf(ur_text)
        pdf.multi_cell(0, 7, formatted_text, align='R')

    if not result.get('has_disease', False):
        disease_label = "Healthy"
    elif not result.get('image_matches_selected_crop', True):
        disease_label = "Mismatch"
    else:
        disease_label = disease_en

    raw_name = f"{crop_name}_{disease_label}"
    sanitized_name = re.sub(r'[^a-zA-Z0-9_\-]', '_', raw_name)
    unique_suffix = uuid.uuid4().hex[:6]
    filename = f"{re.sub(r'_+', '_', sanitized_name).strip('_')}_{unique_suffix}.pdf"

    out_path = os.path.join(REPORTS_DIR, filename)
    pdf.output(out_path)
    return out_path

# ---------------------------------------------------------------------------
# Gradio App Assembly
# ---------------------------------------------------------------------------
def process_diagnosis(pil_image, crop_choice):
    if not crop_choice:
        yield (
            english_block('<div>Select a crop before submitting.</div>'),
            urdu_block('<div>براہ کرم فصل کا انتخاب کریں۔</div>'),
            None,
            gr.update(interactive=False)
        )
        return

    if pil_image is None:
        yield (
            english_block('<div>Upload a crop photo in Step 2.</div>'),
            urdu_block('<div>براہ کرم فصل کی تصویر اپلوڈ کریں۔</div>'),
            None,
            gr.update(interactive=False)
        )
        return

    yield (
        get_loader_html_en(),
        get_loader_html_ur(),
        None,
        gr.update(interactive=False)
    )

    try:
        res = diagnose_crop_image(pil_image, crop_choice)
        log_diagnosis(crop_choice, res)
        crop_ur = CROP_NAME_UR.get(crop_choice, crop_choice)

        if not res.get('image_matches_selected_crop', True):
            en, ur = format_mismatch(crop_choice, crop_ur, res.get('likely_actual_crop_en'), res.get('likely_actual_crop_ur'))
        elif not res.get('has_disease', False):
            en, ur = format_healthy(crop_choice, crop_ur)
        else:
            en, ur = format_disease(res, crop_choice, crop_ur)

        pdf_path = build_pdf_report(res, pil_image, crop_choice, crop_ur)
        yield en, ur, res, gr.update(value=pdf_path, interactive=True)

    except Exception as e:
        yield (
            english_block(f'<div>Error processing image: {str(e)}</div>'),
            urdu_block('<div>تصویر کی پروسیسنگ میں خرابی پیش آئی۔</div>'),
            None,
            gr.update(interactive=False)
        )

def clear_all():
    en, ur = format_initial_state()
    return None, None, en, ur, None, gr.update(value=None, interactive=False)

init_en, init_ur = format_initial_state()

with gr.Blocks(css=CUSTOM_CSS, title="Crop Health Diagnoser") as demo:
    state_result = gr.State()

    gr.Markdown(
        "<h1 style='text-align: center; color: #81c784; margin-bottom: 4px; font-size: 2.2rem;'>🌿 Crop Health Diagnoser</h1>"
        "<p style='text-align: center; color: #b0bec5; margin-top: 0; font-size: 1rem;'>AI-Powered Bilingual Crop Disease Detection & Advice</p>"
    )

    gr.HTML(
        "<div class='how-to-use-container'>"
        "  <div class='how-to-use-en'>"
        "    <span class='how-title-en'>How to Use:</span><br>"
        "    <b>1.</b> Select Crop &nbsp;➔&nbsp; <b>2.</b> Upload Photo &nbsp;➔&nbsp; <b>3.</b> Click Submit"
        "  </div>"
        "  <div class='how-to-use-divider'></div>"
        "  <div class='how-to-use-ur'>"
        "    <span class='how-title-ur'>استعمال کا طریقہ:</span><br>"
        "    <b>۱.</b> فصل منتخب کریں &nbsp;➔&nbsp; <b>۲.</b> تصویر اپلوڈ کریں &nbsp;➔&nbsp; <b>۳.</b> تجزیہ کریں"
        "  </div>"
        "</div>"
    )

    with gr.Row():
        with gr.Column(scale=1):
            pass
        with gr.Column(scale=2, elem_id="crop-select-wrap"):
            crop_dropdown = gr.Dropdown(
                choices=CROP_CHOICES,
                value=None,
                label="Step 1: Select Crop  |  مرحلہ ۱: فصل منتخب کریں",
                interactive=True,
            )
        with gr.Column(scale=1):
            pass

    with gr.Row(elem_classes=["three-col-row"]):
        with gr.Column(scale=1):
            en_output = gr.HTML(value=init_en)

        with gr.Column(scale=1):
            crop_image = gr.Image(
                type="pil",
                label="Step 2: Upload Crop Photo  |  مرحلہ ۲: تصویر اپلوڈ کریں",
                elem_id="crop-image-box",
            )

        with gr.Column(scale=1):
            ur_output = gr.HTML(value=init_ur)

    with gr.Row(elem_classes=["action-row"]):
        submit_btn = gr.Button("Submit / تجزیہ کریں", elem_classes=["btn-submit"])
        clear_btn = gr.Button("Clear / صاف کریں", elem_classes=["btn-neutral"])
        pdf_download_btn = gr.DownloadButton("Download PDF 📄", elem_classes=["btn-neutral"], interactive=False)

    submit_btn.click(
        fn=process_diagnosis,
        inputs=[crop_image, crop_dropdown],
        outputs=[en_output, ur_output, state_result, pdf_download_btn],
    )

    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[crop_dropdown, crop_image, en_output, ur_output, state_result, pdf_download_btn],
    )

if __name__ == "__main__":
    # default_concurrency_limit lets multiple users' Gemini calls run in
    # parallel instead of queuing one-at-a-time — these are I/O-bound network
    # waits, not local compute, so there's no CPU-tier reason to serialize them.
    demo.queue(default_concurrency_limit=10).launch()