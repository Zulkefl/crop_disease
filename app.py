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

ALL_CROPS = sorted(list(PDF_CROPS.keys()))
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
# UI Helpers & Mobile-Optimized CSS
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

*, html, body, .gradio-container, .gradio-container * {
    font-family: 'Libre Baskerville', 'Noto Nastaliq Urdu', Georgia, serif !important;
    box-sizing: border-box;
}

body, .gradio-container {
    background-color: #121814 !important;
}

.gradio-container {
    max-width: 1000px !important;
    padding: 8px !important;
}

/* Custom Scrollbars */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: #121814;
}
::-webkit-scrollbar-thumb {
    background: #2e4032;
    border-radius: 4px;
}

/* Header Styling */
.app-title {
    font-size: 1.6rem !important;
    font-weight: 700;
    color: #81c784 !important;
    text-align: center;
    margin: 4px 0 2px 0 !important;
}

.app-subtitle {
    font-size: 0.85rem !important;
    color: #b0bec5 !important;
    text-align: center;
    margin-bottom: 12px !important;
}

/* Universal Label Fix for Urdu Nastaliq Text Overflow */
label span, .block-title, .gr-label, [data-testid="block-label"] {
    line-height: 2.2 !important;
    font-size: 0.95rem !important;
    color: #e4ebe5 !important;
    padding-bottom: 4px !important;
    background: transparent !important;
    white-space: normal !important;
}

/* Force dark theme containers to override light component boxes */
.gr-box, .gr-form, .gradio-container .block {
    background-color: #161e17 !important;
    border-color: #2e4032 !important;
    border-radius: 8px !important;
}

/* How to Use Box Fixes (High Contrast) */
.how-to-use-container {
    display: flex;
    flex-direction: column;
    background: #1b241e !important;
    border: 1px solid #2e4032 !important;
    border-radius: 8px;
    padding: 10px 12px !important;
    margin-bottom: 12px !important;
    gap: 6px;
}

.how-to-use-en {
    text-align: left;
    color: #ffffff !important;
    font-size: 0.82rem !important;
    line-height: 1.4 !important;
}

.how-to-use-divider {
    height: 1px;
    background-color: #2e4032;
    width: 100%;
}

.how-to-use-ur {
    text-align: right;
    direction: rtl;
    font-family: 'Noto Nastaliq Urdu', serif !important;
    color: #ffffff !important;
    font-size: 0.85rem !important;
    line-height: 2.1 !important;
}

/* Form Dropdowns & Inputs */
#crop-select-wrap select, 
#crop-select-wrap input, 
#crop-select-wrap .single-select {
    min-height: 48px !important;
    background-color: #1b241e !important;
    border: 1.5px solid #2e4032 !important;
    color: #ffffff !important;
    border-radius: 8px !important;
    font-size: 0.95rem !important;
}

.result-card {
    background: #1b241e;
    border: 1.5px solid #2e4032;
    border-radius: 12px;
    padding: 14px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.2);
}

.urdu-block {
    direction: rtl !important;
    text-align: right !important;
    font-family: 'Noto Nastaliq Urdu', serif !important;
    line-height: 2.2 !important;
    color: #e4ebe5;
}
.urdu-block h3 {
    text-align: right !important;
    color: #81c784 !important;
    margin-top: 0;
    font-size: 1.15rem;
    border-bottom: 1px solid #2e4032;
    padding-bottom: 6px;
}

.en-block {
    direction: ltr !important;
    text-align: left !important;
    color: #e4ebe5;
    line-height: 1.6 !important;
}
.en-block h3 {
    color: #81c784 !important;
    margin-top: 0;
    font-size: 1.15rem;
    border-bottom: 1px solid #2e4032;
    padding-bottom: 6px;
}

#crop-image-box {
    border: 2px dashed #388e3c !important;
    border-radius: 10px !important;
    background: #161e17 !important;
    margin-bottom: 8px;
}

.action-row button, .action-row a {
    min-height: 48px !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    cursor: pointer !important;
}

.btn-submit {
    background: linear-gradient(135deg, #2e7d32, #1b5e20) !important;
    color: #ffffff !important;
    border: none !important;
}

.btn-neutral {
    background: #253327 !important;
    color: #e4ebe5 !important;
    border: 1px solid #384d3b !important;
}

/* Mobile Specific Adjustments */
@media (max-width: 768px) {
    .gradio-container {
        padding: 4px !important;
    }
    
    .app-title {
        font-size: 1.35rem !important;
    }
    
    .app-subtitle {
        font-size: 0.78rem !important;
        margin-bottom: 8px !important;
    }

    .result-card {
        min-height: auto !important;
        max-height: none !important;
        overflow-y: visible !important;
        padding: 12px !important;
    }

    .action-row button, .action-row a {
        min-height: 50px !important;
        font-size: 1rem !important;
    }
}
'''

def urdu_block(inner_html):
    return f'<div class="result-card urdu-block">{inner_html}</div>'

def english_block(inner_html):
    return f'<div class="result-card en-block">{inner_html}</div>'

def get_loader_html_en():
    return english_block('<h3>Analyzing Image...</h3><p>Please wait while the image is being evaluated.</p>')

def get_loader_html_ur():
    return urdu_block('<h3>تجزیہ ہو رہا ہے...</h3><p>براہ کرم انتظار کریں، تصویر کا تجزیہ کیا جا رہا ہے۔</p>')

def format_initial_state():
    en = english_block('<h3>Diagnosis Result</h3><div>Select a crop and upload a photo from the controls, then tap <b>Submit</b>.</div>')
    ur = urdu_block('<h3>تشخیص کا نتیجہ</h3><div>کنٹرولز سے فصل کا انتخاب کریں اور تصویر اپلوڈ کریں، پھر <b>تجزیہ کریں</b> پر ٹیپ کریں۔</div>')
    return en, ur

def format_mismatch(crop_name, crop_name_ur, likely_en, likely_ur):
    en = english_block(f'<h3 style="color: #e57373 !important;">⚠️ Mismatch Detected</h3><p>Photo does not match <b>{crop_name}</b>. It appears to show <b>{likely_en or "a different crop"}</b>.</p>')
    ur = urdu_block(f'<h3 style="color: #e57373 !important;">⚠️ غیر متعلقہ تصویر</h3><p>یہ تصویر <b>{crop_name_ur}</b> کی معلوم نہیں ہوتی۔ یہ <b>{likely_ur or likely_en or "کسی اور فصل"}</b> کی معلوم ہوتی ہے۔</p>')
    return en, ur

def format_healthy(crop_name, crop_name_ur):
    en = english_block(f'<h3>✅ Healthy Crop</h3><p><b>Crop:</b> {crop_name}</p><p>No visible signs of disease detected.</p>')
    ur = urdu_block(f'<h3>✅ صحت مند فصل</h3><p><b>فصل:</b> {crop_name_ur}</p><p>بیماری کی کوئی علامات ظاہر نہیں ہوئی ہیں۔</p>')
    return en, ur

def format_disease(result, crop_name, crop_name_ur):
    disease_en = result.get('disease_name_en', 'Unknown')
    disease_ur = result.get('disease_name_ur', 'نامعلوم')
    symptoms_en = result.get('symptoms_en', '')
    symptoms_ur = result.get('symptoms_ur', '')
    diagnosis_en = result.get('diagnosis_en', '')
    diagnosis_ur = result.get('diagnosis_ur', '')

    en = english_block(f'<h3>⚠️ {disease_en}</h3><p><b>Crop:</b> {crop_name}</p><p><b>Symptoms:</b> {symptoms_en}</p><p><b>Management:</b> {diagnosis_en}</p>')
    ur = urdu_block(f'<h3>⚠️ {disease_ur}</h3><p><b>فصل:</b> {crop_name_ur}</p><p><b>علامات:</b> {symptoms_ur}</p><p><b>علاج:</b> {diagnosis_ur}</p>')
    return en, ur

# ---------------------------------------------------------------------------
# PDF Generation
# ---------------------------------------------------------------------------
def build_pdf_report(result, pil_image, crop_name, crop_name_ur):
    pdf = FPDF(format='A4')
    pdf.add_page()
    
    if os.path.isfile(BASKERVILLE_REGULAR_PATH):
        pdf.add_font('Baskerville', '', BASKERVILLE_REGULAR_PATH)
        pdf.add_font('Baskerville', 'B', BASKERVILLE_BOLD_PATH)
        en_font = 'Baskerville'
    else:
        en_font = 'Helvetica'

    pdf.set_font(en_font, 'B', 16)
    pdf.cell(0, 10, 'Crop Health Diagnostic Report', ln=True, align='C')
    pdf.ln(4)

    if pil_image:
        temp_img_path = os.path.join(REPORTS_DIR, f'temp_{uuid.uuid4().hex}.jpg')
        pil_image.save(temp_img_path)
        pdf.image(temp_img_path, x=70, w=70)
        pdf.ln(6)

    disease_en = result.get('disease_name_en', 'Healthy' if not result.get('has_disease') else 'Unknown')
    pdf.set_font(en_font, 'B', 12)
    pdf.cell(0, 7, f'Crop: {crop_name} | Disease: {disease_en}', ln=True)
    pdf.set_font(en_font, '', 10)
    pdf.multi_cell(0, 5, f'Symptoms: {result.get("symptoms_en", "None")}\n\nManagement: {result.get("diagnosis_en", "None")}')

    out_path = os.path.join(REPORTS_DIR, f"{re.sub(r'[^a-zA-Z0-9]', '_', crop_name)}_report.pdf")
    pdf.output(out_path)
    return out_path

# ---------------------------------------------------------------------------
# Gradio Assembly
# ---------------------------------------------------------------------------
def process_diagnosis(pil_image, crop_choice):
    if not crop_choice or pil_image is None:
        yield (
            english_block('<div>Please select a crop and upload a photo.</div>'),
            urdu_block('<div>براہ کرم فصل منتخب کریں اور تصویر اپلوڈ کریں۔</div>'),
            None,
            gr.update(interactive=False)
        )
        return

    yield (get_loader_html_en(), get_loader_html_ur(), None, gr.update(interactive=False))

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
        yield en, ur, res, gr.update(value=pdf_path, interactive=True)

    except Exception as e:
        yield (
            english_block(f'<div>Error: {str(e)}</div>'),
            urdu_block('<div>پروسیسنگ میں خرابی پیش آئی۔</div>'),
            None,
            gr.update(interactive=False)
        )

def clear_all():
    en, ur = format_initial_state()
    return ALL_CROPS[0], None, en, ur, None, gr.update(value=None, interactive=False)

init_en, init_ur = format_initial_state()

with gr.Blocks(css=CUSTOM_CSS, title="Crop Health Diagnoser") as demo:
    state_result = gr.State()

    gr.HTML("<div class='app-title'>🌿 Crop Health Diagnoser</div>")
    gr.HTML("<div class='app-subtitle'>AI-Powered Bilingual Crop Disease Detection & Advice</div>")

    with gr.Column():
        gr.HTML(
            "<div class='how-to-use-container'>"
            "  <div class='how-to-use-en'><b>1.</b> Select Crop &nbsp;➔&nbsp; <b>2.</b> Upload Photo &nbsp;➔&nbsp; <b>3.</b> Submit</div>"
            "  <div class='how-to-use-divider'></div>"
            "  <div class='how-to-use-ur'><b>۱.</b> فصل منتخب کریں &nbsp;➔&nbsp; <b>۲.</b> تصویر اپلوڈ کریں &nbsp;➔&nbsp; <b>۳.</b> تجزیہ کریں</div>"
            "</div>"
        )

        crop_dropdown = gr.Dropdown(
            choices=CROP_CHOICES,
            value=ALL_CROPS[0],
            label="Step 1: Select Crop | مرحلہ ۱: فصل منتخب کریں",
            interactive=True,
            elem_id="crop-select-wrap"
        )

        crop_image = gr.Image(
            type="pil",
            label="Step 2: Upload Crop Photo | مرحلہ ۲: تصویر اپلوڈ کریں",
            elem_id="crop-image-box",
        )

        with gr.Column(elem_classes=["action-row"]):
            submit_btn = gr.Button("Submit / تجزیہ کریں", elem_classes=["btn-submit"])
            clear_btn = gr.Button("Clear / صاف کریں", elem_classes=["btn-neutral"])
            pdf_download_btn = gr.DownloadButton("Download PDF 📄", elem_classes=["btn-neutral"], interactive=False)

    gr.Markdown("<h3 style='text-align: center; color: #81c784; margin-top: 12px;'>Diagnostic Results / نتائج</h3>")

    with gr.Tabs():
        with gr.Tab("English Diagnosis"):
            en_output = gr.HTML(value=init_en)
        with gr.Tab("اردو میں تشخیص"):
            ur_output = gr.HTML(value=init_ur)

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
    demo.launch()