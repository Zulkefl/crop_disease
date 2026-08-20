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

ALL_CROPS = list(PDF_CROPS.keys())
MODEL = 'gemini-3.6-flash'

client = genai.Client(api_key=os.environ.get('GEMINI_API_KEY', ''))

FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')
URDU_FONT_PATH = os.path.join(FONTS_DIR, 'NotoNastaliqUrdu-Regular.ttf')
BASKERVILLE_REGULAR_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Regular.ttf')
BASKERVILLE_BOLD_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Bold.ttf')
BASKERVILLE_ITALIC_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Italic.ttf')
REPORTS_DIR = '/tmp/crop_disease_reports'
os.makedirs(REPORTS_DIR, exist_ok=True)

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

# ---------------------------------------------------------------------------
# Prompt & Diagnosis Logic
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = '''You are an assistant that examines a photo submitted as a <<CROP_NAME>> crop photo.

STEP 1 — Crop identity check:
Judge whether the photo plausibly shows a <<CROP_NAME>> plant (leaf, stem, field, or crop part). Default to assuming it matches when unsure.

STEP 2 — Disease diagnosis:
Determine whether the photo shows visible signs of disease using the reference document as primary source. Fallback to agronomic knowledge if needed.

REFERENCE DOCUMENT:
<<REFERENCE_TEXT>>

Respond with ONLY a JSON object in this format:
{"image_matches_selected_crop": true, "likely_actual_crop_en": "", "likely_actual_crop_ur": "", "has_disease": true, "disease_name_en": "Stem rust", "disease_name_ur": "تنے کا زنگ", "crop_name_ur": "گندم", "symptoms_en": "Reddish pustules on stems.", "symptoms_ur": "تنوں پر سرخ دانے۔", "diagnosis_en": "Apply fungicide.", "diagnosis_ur": "فنگی سائیڈ کا استعمال کریں۔"}
'''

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

def diagnose_crop_image(pil_image, crop_name):
    system_prompt = build_system_prompt(crop_name, reference_texts.get(crop_name, ""))
    response = generate_with_retry(
        model=MODEL,
        contents=[f'Examine this {crop_name.lower()} photo and return the JSON described.', pil_image],
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=1200,
            response_mime_type='application/json',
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
CROP_CHOICES = [(f'{crop} ({CROP_NAME_UR[crop]})', crop) for crop in ALL_CROPS]

CUSTOM_CSS = '''
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;700&family=Libre+Baskerville:ital,wght@0,400;0,700;1,400&display=swap');

*, html, body, .gradio-container {
    scrollbar-width: auto;
    scrollbar-color: #7cb342 #1a1a1a;
}

.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    font-family: 'Libre Baskerville', 'Noto Nastaliq Urdu', Georgia, serif;
}

/* 3-Column Layout & Equal Height Container */
.three-col-row {
    display: flex !important;
    align-items: stretch !important;
    gap: 16px !important;
}

.result-card {
    background: #232d21;
    border: 1px solid #3d5238;
    border-radius: 12px;
    padding: 18px;
    min-height: 380px;
    height: 100%;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
}

.urdu-block {
    direction: rtl !important;
    text-align: right !important;
    font-family: 'Noto Nastaliq Urdu', serif !important;
    line-height: 2.2 !important;
    font-size: 1.05rem;
    color: #e2ebd8;
}
.urdu-block h3 {
    text-align: right !important;
    direction: rtl !important;
    color: #a5d76e;
    margin-top: 0;
    border-bottom: 1px solid #3d5238;
    padding-bottom: 8px;
}

.en-block {
    direction: ltr !important;
    text-align: left !important;
    font-family: 'Libre Baskerville', Georgia, serif;
    line-height: 1.7;
    font-size: 0.98rem;
    color: #e2ebd8;
}
.en-block h3 {
    color: #a5d76e;
    margin-top: 0;
    border-bottom: 1px solid #3d5238;
    padding-bottom: 8px;
}

/* Unified Action Buttons Row */
.action-row {
    display: flex !important;
    flex-direction: row !important;
    gap: 12px !important;
    margin-top: 16px !important;
}
.action-row button {
    flex: 1 1 0 !important;
    height: 48px !important;
    font-size: 1.02rem !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}

#crop-image-box {
    border: 2px dashed #7cb342 !important;
    border-radius: 12px !important;
    background: #1c261b !important;
}
'''

def urdu_block(inner_html):
    return f'<div class="result-card urdu-block">{inner_html}</div>'

def english_block(inner_html):
    return f'<div class="result-card en-block">{inner_html}</div>'

def format_initial_state():
    en = english_block('<h3>Diagnosis Result (English)</h3><div>Upload a photo in Step 2 and click Submit to run diagnosis.</div>')
    ur = urdu_block('<h3>تشخیص کا نتیجہ (اردو)</h3><div>مرحلہ 2 میں تصویر اپلوڈ کریں اور تشخیص کے لیے Submit پر کلک کریں۔</div>')
    return en, ur

def format_mismatch(crop_name, crop_name_ur, likely_en, likely_ur):
    en = english_block(f'<h3>⚠️ Mismatch Detected</h3><div>Photo does not match <b>{crop_name}</b>. It looks like <b>{likely_en or "another crop"}</b>.</div>')
    ur = urdu_block(f'<h3>⚠️ غیر متعلقہ تصویر</h3><div>یہ تصویر <b>{crop_name_ur}</b> کی معلوم نہیں ہوتی۔ یہ <b>{likely_ur or likely_en or "کسی اور فصل"}</b> کی معلوم ہوتی ہے۔</div>')
    return en, ur

def format_healthy(crop_name, crop_name_ur):
    en = english_block(f'<h3>✅ Healthy Crop</h3><div><b>{crop_name}</b> photo shows no visible signs of disease.</div>')
    ur = urdu_block(f'<h3>✅ صحت مند فصل</h3><div><b>{crop_name_ur}</b> میں بیماری کی کوئی علامات نہیں ملی ہیں۔</div>')
    return en, ur

def format_disease(result, crop_name, crop_name_ur):
    disease_en = result.get('disease_name_en', 'Unknown')
    disease_ur = result.get('disease_name_ur', 'نامعلوم')
    symptoms_en = result.get('symptoms_en', '')
    symptoms_ur = result.get('symptoms_ur', '')
    diagnosis_en = result.get('diagnosis_en', '')
    diagnosis_ur = result.get('diagnosis_ur', '')

    en = english_block(f'<h3>⚠️ {disease_en}</h3><p><b>Crop:</b> {crop_name}</p><p><b>Symptoms:</b><br>{symptoms_en}</p><p><b>Management:</b><br>{diagnosis_en}</p>')
    ur = urdu_block(f'<h3>⚠️ {disease_ur}</h3><p><b>فصل:</b> {crop_name_ur}</p><p><b>علامات:</b><br>{symptoms_ur}</p><p><b>تجویز کردہ علاج:</b><br>{diagnosis_ur}</p>')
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

    # Title Banner
    pdf.set_font(en_font, 'B', 18)
    pdf.cell(0, 10, 'Crop Health Diagnostic Report', ln=True, align='C')
    
    now_pkt = datetime.now(PKT).strftime('%Y-%m-%d %H:%M PST')
    pdf.set_font(en_font, 'I', 9)
    pdf.cell(0, 6, f'Generated on: {now_pkt}', ln=True, align='C')
    pdf.ln(4)

    # Embedded Photo
    if pil_image:
        temp_img_path = os.path.join(REPORTS_DIR, f'temp_{uuid.uuid4().hex}.jpg')
        pil_image.save(temp_img_path)
        pdf.image(temp_img_path, x=70, w=70)
        pdf.ln(6)

    # English Output Section
    disease_en = result.get('disease_name_en', 'N/A')
    symptoms_en = result.get('symptoms_en', 'N/A')
    diagnosis_en = result.get('diagnosis_en', 'N/A')

    pdf.set_font(en_font, 'B', 12)
    pdf.cell(0, 7, f'Crop: {crop_name} | Disease: {disease_en}', ln=True)
    pdf.set_font(en_font, '', 10)
    pdf.multi_cell(0, 5, f'Symptoms: {symptoms_en}\nManagement: {diagnosis_en}')
    pdf.ln(6)

    # Urdu Output Section
    if os.path.isfile(URDU_FONT_PATH):
        disease_ur = result.get('disease_name_ur', 'دستیاب نہیں')
        symptoms_ur = result.get('symptoms_ur', 'دستیاب نہیں')
        diagnosis_ur = result.get('diagnosis_ur', 'دستیاب نہیں')

        pdf.set_font('UrduFont', '', 12)
        ur_text = f'فصل: {crop_name_ur} | تشخیص: {disease_ur}\nعلامات: {symptoms_ur}\nتجویز: {diagnosis_ur}'
        formatted_text = ur_text if shaping_enabled else shape_urdu_for_pdf(ur_text)
        pdf.multi_cell(0, 7, formatted_text, align='R')

    filename = f"crop_report_{int(time.time())}.pdf"
    out_path = os.path.join(REPORTS_DIR, filename)
    pdf.output(out_path)
    return out_path

# ---------------------------------------------------------------------------
# Gradio App Assembly
# ---------------------------------------------------------------------------
def process_diagnosis(pil_image, crop_choice):
    if not crop_choice:
        return (
            english_block('<div>Select a crop before submitting.</div>'),
            urdu_block('<div>براہ کرم فصل کا انتخاب کریں۔</div>'),
            None,
            gr.update(visible=False)
        )
    if pil_image is None:
        return (
            english_block('<div>Upload a crop photo.</div>'),
            urdu_block('<div>براہ کرم تصویر اپلوڈ کریں۔</div>'),
            None,
            gr.update(visible=False)
        )

    try:
        res = diagnose_crop_image(pil_image, crop_choice)
        crop_ur = CROP_NAME_UR.get(crop_choice, crop_choice)

        if not res.get('image_matches_selected_crop', True):
            en, ur = format_mismatch(crop_choice, crop_ur, res.get('likely_actual_crop_en'), res.get('likely_actual_crop_ur'))
        elif not res.get('has_disease', False):
            en, ur = format_healthy(crop_choice, crop_ur)
        else:
            en, ur = format_disease(res, crop_choice, crop_ur)

        pdf_path = build_pdf_report(res, pil_image, crop_choice, crop_ur)
        return en, ur, res, gr.update(value=pdf_path, visible=True)

    except Exception as e:
        return (
            english_block(f'<div>Error processing image: {str(e)}</div>'),
            urdu_block('<div>تصویر کی پروسیسنگ میں خرابی پیش آئی۔</div>'),
            None,
            gr.update(visible=False)
        )

def clear_all():
    en, ur = format_initial_state()
    return None, None, en, ur, None, gr.update(visible=False)

init_en, init_ur = format_initial_state()

with gr.Blocks(css=CUSTOM_CSS, title="Crop Health Diagnoser") as demo:
    state_result = gr.State()

    gr.Markdown(
        "<h1 style='text-align: center; color: #a5d76e; margin-bottom: 4px;'>🌿 Crop Health Diagnoser</h1>"
        "<p style='text-align: center; color: #b0bec5; margin-top: 0;'>AI-Powered Bilingual Crop Disease Detection & Advice</p>"
    )

    # Step 1: Centered Dropdown
    with gr.Row():
        with gr.Column(scale=1):
            pass
        with gr.Column(scale=2, elem_id="crop-select-wrap"):
            crop_dropdown = gr.Dropdown(
                choices=CROP_CHOICES,
                value=ALL_CROPS[0],
                label="Step 1: Select Crop / مرحلہ 1: فصل منتخب کریں",
                interactive=True,
            )
        with gr.Column(scale=1):
            pass

    # Step 2: 3-Column Side-by-Side Area
    with gr.Row(elem_classes=["three-col-row"]):
        with gr.Column(scale=1):
            en_output = gr.HTML(value=init_en)

        with gr.Column(scale=1):
            crop_image = gr.Image(
                type="pil",
                label="Step 2: Upload Crop Photo / مرحلہ 2: تصویر اپلوڈ کریں",
                elem_id="crop-image-box",
            )

        with gr.Column(scale=1):
            ur_output = gr.HTML(value=init_ur)

    # Step 3: Equal-Width Single Button Row
    with gr.Row(elem_classes=["action-row"]):
        submit_btn = gr.Button("Submit / تجزیہ کریں", variant="primary")
        clear_btn = gr.Button("Clear / صاف کریں", variant="secondary")
        pdf_download_btn = gr.Button("Download PDF 📄", variant="secondary")

    # Downloadable PDF File Slot
    pdf_file_output = gr.File(label="Generated PDF Report", visible=False)

    # Event Wiring
    submit_btn.click(
        fn=process_diagnosis,
        inputs=[crop_image, crop_dropdown],
        outputs=[en_output, ur_output, state_result, pdf_file_output],
    )

    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[crop_dropdown, crop_image, en_output, ur_output, state_result, pdf_file_output],
    )

    pdf_download_btn.click(
        fn=lambda path: path if path else None,
        inputs=[pdf_file_output],
        outputs=[pdf_file_output]
    )

if __name__ == "__main__":
    demo.launch()