import os
import json
import re
import time

import pdfplumber
import gradio as gr
from google import genai
from google.genai import types
from google.genai.errors import ClientError

from fpdf import FPDF
import arabic_reshaper
from bidi.algorithm import get_display

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# PDF_CROPS: document-grounded — reference PDFs live in "reference_docs/"
PDF_CROPS = {
    'Wheat': 'reference_docs/7-9-Diseases-of-Wheat.pdf',
    'Rice': 'reference_docs/2-6-Diseases-of-Rice.pdf',
    'Cotton': 'reference_docs/15-17-Diseases-of-Cotton.pdf',
    'Maize': 'reference_docs/10-11-Diseases-of-Maize.pdf',
    'Sugercane': 'reference_docs/18-21-Diseases-of-Sugarcane.pdf',
    # Soybean is now the only crop still grounded on the combined oilseed
    # lecture note (gau.edu.bd). Groundnut, Sesamum, Safflower, and Sunflower
    # each got their own dedicated reference PDF, so they're split out below.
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

# SEARCH_CROPS removed — every crop shown in the app now has real PDF
# backing. Add a crop here only once you've sourced a reference document
# for it (see PDF_CROPS above).
ALL_CROPS = list(PDF_CROPS.keys())

MODEL = 'gemini-3.6-flash'  # main diagnosis model (GA multimodal)

client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])  # set as a Space secret, not hardcoded

# Fonts used only for PDF report generation (see build_pdf_report below).
FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')
URDU_FONT_PATH = os.path.join(FONTS_DIR, 'NotoNastaliqUrdu-Regular.ttf')
BASKERVILLE_REGULAR_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Regular.ttf')
BASKERVILLE_BOLD_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Bold.ttf')
BASKERVILLE_ITALIC_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Italic.ttf')
REPORTS_DIR = '/tmp/crop_disease_reports'
os.makedirs(REPORTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Step 1 — Load all reference PDFs as text once, when the app starts
# ---------------------------------------------------------------------------
def extract_pdf_text(pdf_path):
    all_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text:
                all_text.append(f'--- Page {page_num} ---\n{text}')
    return '\n\n'.join(all_text)


def load_reference_text(path):
    """Loads a .pdf (parsed via pdfplumber) or a plain .txt reference file —
    lets multiple crops share one source file without re-parsing it."""
    if path.lower().endswith('.txt'):
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    return extract_pdf_text(path)


_unique_reference_paths = set(PDF_CROPS.values())
_loaded_reference_texts = {path: load_reference_text(path) for path in _unique_reference_paths}
reference_texts = {name: _loaded_reference_texts[path] for name, path in PDF_CROPS.items()}


# ---------------------------------------------------------------------------
# Step 2 — Prompt template and JSON parsing
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = '''You are an assistant that examines a photo submitted as a <<CROP_NAME>> crop photo.

STEP 1 — Crop identity check (use your general visual knowledge here, not the reference document):
Judge whether the photo plausibly shows a <<CROP_NAME>> plant (leaf, stem, field, or crop part). Only flag
a mismatch if you are reasonably confident the photo shows a clearly different, identifiable crop (e.g.
selected crop is Wheat but the photo is obviously rice, cotton, or maize). If the photo is a zoomed-in
leaf/lesion shot, unclear, or could plausibly be <<CROP_NAME>>, do NOT treat it as a mismatch — default to
assuming it matches when unsure.

STEP 2 — Disease diagnosis (ONLY if Step 1 found no mismatch):
Determine whether the photo shows visible signs of disease. Use the reference document below as your
PRIMARY source for identifying the disease and its symptoms. If the disease you identify is not covered
by the reference document, or the document doesn't include specific management/treatment steps for it,
do NOT say so and do NOT leave the fields empty or vague — instead fall back to your own general
agricultural knowledge and give real, standard, widely-accepted management advice for that disease, the
same way an experienced agronomist would. The reference document is preferred whenever it has the answer;
your own knowledge is the fallback so the farmer always gets usable, concrete guidance either way. If
Step 1 found a mismatch, SKIP this step entirely: leave has_disease false and the symptom/diagnosis fields
empty, since the <<CROP_NAME>> reference document does not apply to a different crop.

REFERENCE DOCUMENT:
<<REFERENCE_TEXT>>

Respond with ONLY a JSON object, no other text before or after it. Here is an example of the exact format
to follow (use your own real assessment based on the image and document, not these example values):

{"image_matches_selected_crop": true, "likely_actual_crop_en": "", "likely_actual_crop_ur": "", "has_disease": true, "disease_name_en": "Stem/black rust", "disease_name_ur": "تنے کا سیاہ زنگ", "crop_name_ur": "گندم", "symptoms_en": "Reddish-brown pustules appear on leaves, stems and sheaths. The pustules often merge together as infection spreads. Later in the season they turn dark brown to black.", "symptoms_ur": "پتوں، تنوں اور غلافوں پر سرخی مائل بھورے دانے نمودار ہوتے ہیں۔ انفیکشن پھیلنے کے ساتھ یہ دانے اکثر آپس میں مل جاتے ہیں۔ موسم کے آخر میں یہ گہرے بھورے سے سیاہ ہو جاتے ہیں۔", "diagnosis_en": "Spray Zineb at 2.5 kg/ha or Propioconazole at 0.1 percent. Avoid excess nitrogen fertilizer and grow resistant varieties.", "diagnosis_ur": "زائنیب 2.5 کلوگرام فی ہیکٹر یا پروپیوکونازول 0.1 فیصد کا اسپرے کریں۔ نائٹروجن کھاد کا زیادہ استعمال نہ کریں اور بیماری کے خلاف مزاحم اقسام کاشت کریں۔"}

Field rules:
- image_matches_selected_crop: true if the photo plausibly shows <<CROP_NAME>>, false only if you're
  reasonably confident it's a clearly different common crop. Default to true when unsure. Always include
  this field first.
- likely_actual_crop_en / likely_actual_crop_ur: ONLY meaningful if image_matches_selected_crop is false —
  your best guess at the actual crop, in English and natural Urdu script. If you genuinely can't tell, use
  "Unclear" / "واضح نہیں". If image_matches_selected_crop is true, leave both as empty strings "".
- has_disease: true or false, based on what you observe in the image. Always false if
  image_matches_selected_crop is false.
- disease_name_en / disease_name_ur: the disease name — from the reference document when it's covered
  there, or your own best identification when it isn't — given in both English and natural, fluent Urdu
  (proper Urdu script, not Roman/transliterated Urdu). Always give a real disease name, never a phrase
  like "not covered" or "unknown". If has_disease is false, use "None - appears healthy" for _en and
  "کوئی بیماری نہیں - صحت مند" for _ur.
- symptoms_en: EXACTLY 3 short sentences describing the visible symptoms — drawn from the reference
  document when available, otherwise from your own knowledge of how that disease presents. If has_disease
  is false, use an empty string.
- symptoms_ur: a natural, fluent Urdu translation of symptoms_en — proper grammar and word order for a
  Urdu-speaking farmer to read easily, not a literal word-for-word translation. Empty string if has_disease
  is false.
- crop_name_ur: the natural Urdu word for the crop itself (<<CROP_NAME>>), NOT the disease name — e.g.
  wheat -> گندم, rice -> چاول, cotton -> کپاس, maize -> مکئی, sugarcane -> گنا. Always include this field
  regardless of has_disease or image_matches_selected_crop.
- diagnosis_en: 2-3 short sentences with concrete management/treatment steps — taken from the reference
  document whenever it covers this disease, and otherwise standard, widely-accepted agronomic advice from
  your own knowledge. Always give real, actionable steps a farmer can follow; never say the topic isn't
  covered and never leave this vague. Empty string only if has_disease is false.
- diagnosis_ur: a natural, fluent Urdu translation of diagnosis_en, same rules as symptoms_ur.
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


# ---------------------------------------------------------------------------
# Step 3 — Crop detection (only used for Auto-detect) + diagnosis
# ---------------------------------------------------------------------------
def generate_with_retry(max_retries=2, **kwargs):
    """Wraps client.models.generate_content with short backoff retries on
    429 (rate limit) errors — smooths over brief traffic spikes instead of
    failing the user's request on the first hiccup. Does not help once the
    daily quota is fully exhausted; that still surfaces as an error."""
    delay = 2
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(**kwargs)
        except ClientError as e:
            is_rate_limit = getattr(e, 'code', None) == 429 or '429' in str(e)
            if is_rate_limit and attempt < max_retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise


def diagnose_crop_image(pil_image, crop_name):
    system_prompt = build_system_prompt(crop_name, reference_texts[crop_name])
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
# Step 4 — Gradio app
# ---------------------------------------------------------------------------
# No Auto-detect anymore — crop selection is mandatory. This is faster (one
# Gemini call per request instead of two) and more reliable (no risk of the
# auto-detect step misidentifying the crop and grounding on the wrong doc).
CROP_NAME_UR = {
    'Wheat': 'گندم',
    'Rice': 'چاول',
    'Cotton': 'کپاس',
    'Maize': 'مکئی',
    'Sugercane': 'گنا',
    'Soybean': 'سویابین',
    'Groundnut': 'مونگ پھلی',
    'Sesamum': 'تل',
    'Safflower': 'کسم',
    'Sunflower': 'سورج مکھی',
    'Bajra': 'باجرہ',
    'Chili': 'مرچ',
    'Jowar': 'جوار',
    'Turmeric': 'ہلدی',
}

# Dropdown shows "English (Urdu)" labels, but the value passed into
# gradio_predict is still the plain English crop name — matches PDF_CROPS
# keys, so nothing downstream needs to change.
CROP_CHOICES = [(f'{crop} ({CROP_NAME_UR[crop]})', crop) for crop in ALL_CROPS]

# Loader by vinodjangid07 (uiverse.io/vinodjangid07/popular-owl-27), MIT
# licensed. Shown in the gr.HTML slot only while the model call is running.
LOADER_HTML = '''
<style>
.loader { width: fit-content; height: fit-content; display: flex; align-items: center; justify-content: center; margin: 12px 0; }
.truckWrapper { width: 200px; height: 100px; display: flex; flex-direction: column; position: relative; align-items: center; justify-content: flex-end; overflow-x: hidden; }
.truckBody { width: 130px; height: fit-content; margin-bottom: 6px; animation: motion 1s linear infinite; }
@keyframes motion { 0% { transform: translateY(0px); } 50% { transform: translateY(3px); } 100% { transform: translateY(0px); } }
.truckTires { width: 130px; height: fit-content; display: flex; align-items: center; justify-content: space-between; padding: 0px 10px 0px 15px; position: absolute; bottom: 0; }
.truckTires svg { width: 24px; }
.road { width: 100%; height: 1.5px; background-color: #282828; position: relative; bottom: 0; align-self: flex-end; border-radius: 3px; }
.road::before { content: ""; position: absolute; width: 20px; height: 100%; background-color: #282828; right: -50%; border-radius: 3px; animation: roadAnimation 1.4s linear infinite; border-left: 10px solid white; }
.road::after { content: ""; position: absolute; width: 10px; height: 100%; background-color: #282828; right: -65%; border-radius: 3px; animation: roadAnimation 1.4s linear infinite; border-left: 4px solid white; }
.lampPost { position: absolute; bottom: 0; right: -90%; height: 90px; animation: roadAnimation 1.4s linear infinite; }
@keyframes roadAnimation { 0% { transform: translateX(0px); } 100% { transform: translateX(-350px); } }
</style>
<div class="loader">
  <div class="truckWrapper">
    <div class="truckBody">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 198 93" class="trucksvg">
        <path stroke-width="3" stroke="#282828" fill="#F83D3D" d="M135 22.5H177.264C178.295 22.5 179.22 23.133 179.594 24.0939L192.33 56.8443C192.442 57.1332 192.5 57.4404 192.5 57.7504V89C192.5 90.3807 191.381 91.5 190 91.5H135C133.619 91.5 132.5 90.3807 132.5 89V25C132.5 23.6193 133.619 22.5 135 22.5Z"></path>
        <path stroke-width="3" stroke="#282828" fill="#7D7C7C" d="M146 33.5H181.741C182.779 33.5 183.709 34.1415 184.078 35.112L190.538 52.112C191.16 53.748 189.951 55.5 188.201 55.5H146C144.619 55.5 143.5 54.3807 143.5 53V36C143.5 34.6193 144.619 33.5 146 33.5Z"></path>
        <path stroke-width="2" stroke="#282828" fill="#282828" d="M150 65C150 65.39 149.763 65.8656 149.127 66.2893C148.499 66.7083 147.573 67 146.5 67C145.427 67 144.501 66.7083 143.873 66.2893C143.237 65.8656 143 65.39 143 65C143 64.61 143.237 64.1344 143.873 63.7107C144.501 63.2917 145.427 63 146.5 63C147.573 63 148.499 63.2917 149.127 63.7107C149.763 64.1344 150 64.61 150 65Z"></path>
        <rect stroke-width="2" stroke="#282828" fill="#FFFCAB" rx="1" height="7" width="5" y="63" x="187"></rect>
        <rect stroke-width="2" stroke="#282828" fill="#282828" rx="1" height="11" width="4" y="81" x="193"></rect>
        <rect stroke-width="3" stroke="#282828" fill="#DFDFDF" rx="2.5" height="90" width="121" y="1.5" x="6.5"></rect>
        <rect stroke-width="2" stroke="#282828" fill="#DFDFDF" rx="2" height="4" width="6" y="84" x="1"></rect>
      </svg>
    </div>
    <div class="truckTires">
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 30 30" class="tiresvg">
        <circle stroke-width="3" stroke="#282828" fill="#282828" r="13.5" cy="15" cx="15"></circle>
        <circle fill="#DFDFDF" r="7" cy="15" cx="15"></circle>
      </svg>
      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 30 30" class="tiresvg">
        <circle stroke-width="3" stroke="#282828" fill="#282828" r="13.5" cy="15" cx="15"></circle>
        <circle fill="#DFDFDF" r="7" cy="15" cx="15"></circle>
      </svg>
    </div>
    <div class="road"></div>
    <svg xml:space="preserve" viewBox="0 0 453.459 453.459" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns="http://www.w3.org/2000/svg" id="Capa_1" version="1.1" fill="#000000" class="lampPost">
      <path d="M252.882,0c-37.781,0-68.686,29.953-70.245,67.358h-6.917v8.954c-26.109,2.163-45.463,10.011-45.463,19.366h9.993
c-1.65,5.146-2.507,10.54-2.507,16.017c0,28.956,23.558,52.514,52.514,52.514c28.956,0,52.514-23.558,52.514-52.514
c0-5.478-0.856-10.872-2.506-16.017h9.992c0-9.354-19.352-17.204-45.463-19.366v-8.954h-6.149C200.189,38.779,223.924,16,252.882,16
c29.952,0,54.32,24.368,54.32,54.32c0,28.774-11.078,37.009-25.105,47.437c-17.444,12.968-37.216,27.667-37.216,78.884v113.914
h-0.797c-5.068,0-9.174,4.108-9.174,9.177c0,2.844,1.293,5.383,3.321,7.066c-3.432,27.933-26.851,95.744-8.226,115.459v11.202h45.75
v-11.202c18.625-19.715-4.794-87.527-8.227-115.459c2.029-1.683,3.322-4.223,3.322-7.066c0-5.068-4.107-9.177-9.176-9.177h-0.795
V196.641c0-43.174,14.942-54.283,30.762-66.043c14.793-10.997,31.559-23.461,31.559-60.277C323.202,31.545,291.656,0,252.882,0z
M232.77,111.694c0,23.442-19.071,42.514-42.514,42.514c-23.442,0-42.514-19.072-42.514-42.514c0-5.531,1.078-10.957,3.141-16.017
h78.747C231.693,100.736,232.77,106.162,232.77,111.694z" />
    </svg>
  </div>
</div>
'''

# Custom styling: pulls in a proper Nastaliq webfont for on-screen Urdu (this
# is independent from the PDF font — the browser renders this one, fpdf
# renders its own embedded .ttf) and Libre Baskerville for the English side,
# and makes the three equal-size buttons and the RTL result column behave.
CUSTOM_CSS = '''
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Libre+Baskerville:ital,wght@0,400;0,700;1,400&display=swap');

/* Libre Baskerville across the English-facing UI — title, description,
   step labels, buttons, and the English result column. The Urdu column
   below keeps its own Nastaliq font and is deliberately excluded. */
.gradio-container,
.gradio-container h1,
.gradio-container h2,
.gradio-container p,
.gradio-container label,
.gradio-container button,
.gradio-container input,
.gradio-container select {
    font-family: 'Libre Baskerville', Georgia, serif;
}

.urdu-block {
    direction: rtl;
    text-align: right;
    font-family: 'Noto Nastaliq Urdu', serif;
    line-height: 2;
    font-size: 1.05rem;
}
.urdu-block h3 { text-align: right; direction: rtl; margin: 0 0 10px 0; }
.urdu-block b { font-weight: 700; }
.en-block {
    direction: ltr;
    text-align: left;
    line-height: 1.7;
    font-size: 1.02rem;
    font-family: 'Libre Baskerville', Georgia, serif;
}
.en-block h3 { margin: 0 0 10px 0; font-family: 'Libre Baskerville', Georgia, serif; }
.en-block b { font-weight: 700; }
.action-row .gr-button { flex: 1 1 0; }

/* No-scroll layout: every result/photo box grows to fit its own content
   instead of clipping it behind an internal scrollbar. The page itself can
   still scroll normally — this only stops the little boxes from scrolling
   independently and hiding part of the output from view. */
.no-scroll-box,
.no-scroll-box > div,
.no-scroll-box .wrap,
.no-scroll-box .prose {
    height: auto !important;
    max-height: none !important;
    min-height: 0 !important;
    overflow: visible !important;
}
#crop-image-box,
#crop-image-box > div,
#crop-image-box .image-container,
#crop-image-box .image-frame {
    height: auto !important;
    max-height: none !important;
    overflow: visible !important;
}
#crop-image-box img {
    height: auto !important;
    max-height: 480px !important;
    width: auto !important;
    object-fit: contain !important;
}
'''


def urdu_block(inner_html):
    """Wraps Urdu HTML content in a right-to-left styled div so wrapped /
    multi-line text stays right-aligned, the way a native Urdu reader
    expects — not just Urdu characters sitting in a left-aligned box."""
    return f'<div class="urdu-block">{inner_html}</div>'


def english_block(inner_html):
    """Wraps English HTML content in a plain left-to-right styled div —
    mirrors urdu_block so both sides are the same component type (gr.HTML)
    and can both show the loading animation while a request is in flight."""
    return f'<div class="en-block">{inner_html}</div>'


# ---------------------------------------------------------------------------
# Result formatting — an English HTML string and an Urdu (RTL) HTML string,
# so they can be placed side by side, both able to show the loader too.
# ---------------------------------------------------------------------------
def format_crop_not_selected():
    en = english_block('<div>Please select a crop from the list before submitting.</div>')
    ur = urdu_block('<div>براہ کرم جمع کروانے سے پہلے فہرست سے فصل منتخب کریں۔</div>')
    return en, ur


def format_no_image():
    en = english_block('<div>Please upload a photo of the crop.</div>')
    ur = urdu_block('<div>براہ کرم فصل کی تصویر اپلوڈ کریں۔</div>')
    return en, ur


def format_rate_limited():
    en = english_block(
        '<div>The service is getting a lot of requests right now. Please wait a minute and try again.</div>'
    )
    ur = urdu_block('<div>زیادہ درخواستوں کی وجہ سے سروس مصروف ہے۔ براہ کرم ایک منٹ انتظار کریں اور دوبارہ کوشش کریں۔</div>')
    return en, ur


def format_generic_error(message):
    en = english_block(f'<div>Something went wrong calling the model: {message}</div>')
    ur = urdu_block('<div>ماڈل سے رابطے میں کچھ خرابی پیش آگئی۔</div>')
    return en, ur


def format_unreadable_result(message):
    en = english_block(f'<div>Could not read a result. {message}</div>')
    ur = urdu_block('<div>نتیجہ حاصل نہیں ہو سکا۔</div>')
    return en, ur


def format_mismatch(crop_name, crop_name_ur, likely_en, likely_ur):
    if likely_en and likely_en.lower() not in ('', 'unclear'):
        en = english_block(f'''<h3>⚠️ Wrong Crop Selected?</h3>
<div>This photo doesn't look like <b>{crop_name}</b> — it looks more like <b>{likely_en}</b>.<br><br>
If <b>{likely_en}</b> is in the crop list above, select it and click Submit again. If it's not one of \
the supported crops, this app may not cover it yet.</div>''')
        ur = urdu_block(f'''<h3>⚠️ غلط فصل منتخب کی گئی؟</h3>
<div>یہ تصویر <b>{crop_name_ur}</b> کی نہیں لگتی — یہ <b>{likely_ur or likely_en}</b> لگتی ہے۔<br><br>
اگر <b>{likely_ur or likely_en}</b> اوپر فہرست میں موجود ہے تو اسے منتخب کریں اور دوبارہ جمع کروائیں۔ اگر یہ \
معاون فصلوں میں شامل نہیں تو ممکن ہے یہ ایپ ابھی اسے سپورٹ نہ کرتی ہو۔</div>''')
    else:
        en = english_block(f'''<h3>⚠️ Wrong Crop Selected?</h3>
<div>This photo doesn't look like <b>{crop_name}</b>. Please double-check you selected the right crop \
and uploaded the correct photo, then click Submit again.</div>''')
        ur = urdu_block(f'''<h3>⚠️ غلط فصل منتخب کی گئی؟</h3>
<div>یہ تصویر <b>{crop_name_ur}</b> کی نہیں لگتی۔ براہ کرم درست فصل منتخب کریں اور صحیح تصویر اپلوڈ کریں، پھر \
دوبارہ جمع کروائیں۔</div>''')
    return en, ur


def format_healthy(crop_name, crop_name_ur):
    en = english_block(f'<h3>✅ No Disease Detected — {crop_name} Appears Healthy</h3>')
    ur = urdu_block(f'<h3>✅ کوئی بیماری نہیں ملی — {crop_name_ur} صحت مند ہے</h3>')
    return en, ur


def format_disease(result, crop_name, crop_name_ur):
    disease_en = result.get('disease_name_en', 'Unknown')
    disease_ur = result.get('disease_name_ur', 'نامعلوم')
    symptoms_en = result.get('symptoms_en', 'n/a')
    symptoms_ur = result.get('symptoms_ur', 'دستیاب نہیں')
    diagnosis_en = result.get('diagnosis_en', 'n/a')
    diagnosis_ur = result.get('diagnosis_ur', 'دستیاب نہیں')

    en = english_block(f'''<h3>⚠️ {disease_en}</h3>
<div><b>Detected crop:</b> {crop_name}</div><br>
<div><b>Symptoms:</b><br>{symptoms_en}</div><br>
<div><b>Diagnosis:</b><br>{diagnosis_en}</div>''')

    ur = urdu_block(f'''<h3>⚠️ {disease_ur}</h3>
<div><b>کاشت شدہ فصل:</b> {crop_name_ur}</div><br>
<div><b>علامات:</b><br>{symptoms_ur}</div><br>
<div><b>تشخیص:</b><br>{diagnosis_ur}</div>''')
    return en, ur


# ---------------------------------------------------------------------------
# PDF report generation (uploaded image + English & Urdu diagnosis)
# ---------------------------------------------------------------------------
def shape_urdu_for_pdf(text):
    """fpdf2 writes text left-to-right glyph-by-glyph, so Arabic-script text
    needs to be (a) reshaped into its contextual presentation forms and
    (b) reordered into visual (display) order before handing it to fpdf."""
    if not text:
        return ''
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


def build_pdf_report(result, pil_image, crop_choice, crop_name_ur):
    have_urdu_font = os.path.isfile(URDU_FONT_PATH)
    have_baskerville = (
        os.path.isfile(BASKERVILLE_REGULAR_PATH)
        and os.path.isfile(BASKERVILLE_BOLD_PATH)
        and os.path.isfile(BASKERVILLE_ITALIC_PATH)
    )
    # English font family for the PDF: Libre Baskerville if the three
    # weights are bundled in fonts/, otherwise fall back to fpdf2's built-in
    # Helvetica so the report still generates cleanly either way.
    en_font = 'Baskerville' if have_baskerville else 'Helvetica'

    pdf = FPDF(format='A4')
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    if have_urdu_font:
        pdf.add_font('Urdu', '', URDU_FONT_PATH)
    if have_baskerville:
        pdf.add_font('Baskerville', '', BASKERVILLE_REGULAR_PATH)
        pdf.add_font('Baskerville', 'B', BASKERVILLE_BOLD_PATH)
        pdf.add_font('Baskerville', 'I', BASKERVILLE_ITALIC_PATH)

    # --- Header -------------------------------------------------------
    pdf.set_font(en_font, 'B', 18)
    pdf.set_text_color(30, 30, 30)
    pdf.cell(0, 12, 'Crop Disease Report', ln=True, align='C')

    pdf.set_font(en_font, '', 10)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(0, 6, time.strftime('Generated on %Y-%m-%d %H:%M'), ln=True, align='C')
    pdf.ln(4)
    pdf.set_draw_color(200, 200, 200)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(6)

    pdf.set_text_color(20, 20, 20)
    pdf.set_font(en_font, 'B', 12)
    pdf.cell(0, 8, f'Crop: {crop_choice}', ln=True)

    # --- Uploaded photo -------------------------------------------------
    img_path = os.path.join(REPORTS_DIR, f'_src_{int(time.time() * 1000)}.jpg')
    pil_image.convert('RGB').save(img_path, format='JPEG', quality=88)
    max_img_width = pdf.w - pdf.l_margin - pdf.r_margin
    img_width = min(max_img_width, 110)
    x_center = (pdf.w - img_width) / 2
    pdf.image(img_path, x=x_center, w=img_width)
    pdf.ln(6)
    try:
        os.remove(img_path)
    except OSError:
        pass

    pdf.set_draw_color(200, 200, 200)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(6)

    disease_en = result.get('disease_name_en', 'n/a')
    disease_ur = result.get('disease_name_ur', '')
    symptoms_en = result.get('symptoms_en', '')
    symptoms_ur = result.get('symptoms_ur', '')
    diagnosis_en = result.get('diagnosis_en', '')
    diagnosis_ur = result.get('diagnosis_ur', '')

    # --- English section -------------------------------------------------
    pdf.set_font(en_font, 'B', 14)
    pdf.set_text_color(20, 90, 50)
    pdf.cell(0, 9, 'English', ln=True)

    pdf.set_font(en_font, 'B', 12)
    pdf.set_text_color(20, 20, 20)
    pdf.multi_cell(0, 7, f'Diagnosis: {disease_en}')
    pdf.ln(1)

    if symptoms_en:
        pdf.set_font(en_font, 'B', 11)
        pdf.cell(0, 6, 'Symptoms:', ln=True)
        pdf.set_font(en_font, '', 10.5)
        pdf.multi_cell(0, 6, symptoms_en)
        pdf.ln(1)

    if diagnosis_en:
        pdf.set_font(en_font, 'B', 11)
        pdf.cell(0, 6, 'Management:', ln=True)
        pdf.set_font(en_font, '', 10.5)
        pdf.multi_cell(0, 6, diagnosis_en)

    pdf.ln(4)
    pdf.set_draw_color(200, 200, 200)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(6)

    # --- Urdu section (right-aligned) -------------------------------------
    pdf.set_font(en_font, 'B', 14)
    pdf.set_text_color(20, 90, 50)
    pdf.cell(0, 9, 'Urdu', ln=True, align='R')

    if have_urdu_font:
        pdf.set_font('Urdu', '', 13)
        pdf.set_text_color(20, 20, 20)
        pdf.multi_cell(0, 9, shape_urdu_for_pdf(f'بیماری: {disease_ur}'), align='R')
        pdf.ln(1)

        if symptoms_ur:
            pdf.set_font('Urdu', '', 12)
            pdf.multi_cell(0, 8, shape_urdu_for_pdf(f'علامات: {symptoms_ur}'), align='R')
            pdf.ln(1)

        if diagnosis_ur:
            pdf.set_font('Urdu', '', 12)
            pdf.multi_cell(0, 8, shape_urdu_for_pdf(f'تشخیص: {diagnosis_ur}'), align='R')
    else:
        pdf.set_font(en_font, 'I', 9.5)
        pdf.set_text_color(150, 40, 40)
        pdf.multi_cell(
            0, 6,
            'Urdu font not found (expected fonts/NotoNastaliqUrdu-Regular.ttf in the app repo) — '
            'Urdu text was left out of this PDF. Add the font file to enable it.'
        )

    out_path = os.path.join(REPORTS_DIR, f'crop_report_{int(time.time())}.pdf')
    pdf.output(out_path)
    return out_path


def on_download_click(state):
    if not state or not state.get('result') or not state.get('image'):
        gr.Warning('Please diagnose a photo first, then download the report.')
        return gr.update(value=None, visible=False)
    try:
        pdf_path = build_pdf_report(
            state['result'], state['image'], state['crop_choice'], state['crop_name_ur']
        )
    except Exception as e:
        gr.Warning(f'Could not build the PDF report: {e}')
        return gr.update(value=None, visible=False)
    return gr.update(value=pdf_path, visible=True)


# ---------------------------------------------------------------------------
# Main prediction handler
# ---------------------------------------------------------------------------
def gradio_predict(crop_choice, image):
    # Hide the "Your report" box on every fresh run — it should only reappear
    # once the user explicitly clicks Download PDF Report for this result,
    # never sit there empty as a leftover from a previous photo.
    hide_download = gr.update(value=None, visible=False)

    if crop_choice not in ALL_CROPS:
        en, ur = format_crop_not_selected()
        yield en, ur, None, hide_download
        return

    if image is None:
        en, ur = format_no_image()
        yield en, ur, None, hide_download
        return

    # Show the loader animation on BOTH sides the instant Submit is clicked —
    # the model call below takes 10-20s, so without this the user has no
    # confirmation the click registered.
    yield LOADER_HTML, LOADER_HTML, None, hide_download

    try:
        result = diagnose_crop_image(image, crop_choice)
    except ClientError as e:
        if getattr(e, 'code', None) == 429 or '429' in str(e):
            en, ur = format_rate_limited()
            yield en, ur, None, hide_download
            return
        en, ur = format_generic_error(e)
        yield en, ur, None, hide_download
        return
    except Exception as e:
        en, ur = format_generic_error(e)
        yield en, ur, None, hide_download
        return

    if 'error' in result:
        en, ur = format_unreadable_result(result['error'])
        yield en, ur, None, hide_download
        return

    crop_name = result.get('detected_crop', crop_choice)
    crop_name_ur = result.get('crop_name_ur', crop_name)

    if not result.get('image_matches_selected_crop', True):
        likely_en = (result.get('likely_actual_crop_en') or '').strip()
        likely_ur = (result.get('likely_actual_crop_ur') or '').strip()
        en, ur = format_mismatch(crop_name, crop_name_ur, likely_en, likely_ur)
        yield en, ur, None, hide_download
        return

    if not result.get('has_disease'):
        en, ur = format_healthy(crop_name, crop_name_ur)
        state = {'result': result, 'image': image, 'crop_choice': crop_choice, 'crop_name_ur': crop_name_ur}
        yield en, ur, state, hide_download
        return

    en, ur = format_disease(result, crop_name, crop_name_ur)
    state = {'result': result, 'image': image, 'crop_choice': crop_choice, 'crop_name_ur': crop_name_ur}
    yield en, ur, state, hide_download


with gr.Blocks(title='Multi-Crop Disease Screener', fill_width=False) as demo:
    gr.Markdown('# Multi-Crop Disease Screener')
    gr.Markdown(
        'First pick your crop from the list, then upload a photo, then click Submit. '
        'Supported crops (all document-grounded): Wheat, Rice, Sugercane, Cotton, Maize, '
        'Groundnut, Soybean, Sesamum, Safflower, Sunflower, Bajra, Chili, Jowar, Turmeric.'
    )
    crop_dropdown = gr.Dropdown(choices=CROP_CHOICES, value=None,
                                 label='Step 1: Select your crop (required) — اپنی فصل منتخب کریں')

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=220):
            result_en = gr.HTML(value='', elem_classes='no-scroll-box')
        with gr.Column(scale=1, min_width=280):
            image_input = gr.Image(type='pil', label='Step 2: Upload a photo of the crop — فصل کی تصویر اپلوڈ کریں',
                                    elem_id='crop-image-box')
        with gr.Column(scale=1, min_width=220):
            result_ur = gr.HTML(value='', elem_classes='no-scroll-box')

    with gr.Row(elem_classes='action-row'):
        submit_btn = gr.Button('Submit', variant='primary', size='lg')
        clear_btn = gr.Button('Clear', size='lg')
        download_btn = gr.Button('⬇️ Download PDF Report', size='lg')

    download_file = gr.File(label='Your report', visible=False)

    result_state = gr.State(None)

    submit_btn.click(
        fn=gradio_predict,
        inputs=[crop_dropdown, image_input],
        outputs=[result_en, result_ur, result_state, download_file],
    )
    download_btn.click(
        fn=on_download_click,
        inputs=[result_state],
        outputs=[download_file],
    )
    clear_btn.click(
        fn=lambda: (None, None, '', '', None, gr.update(value=None, visible=False)),
        inputs=[],
        outputs=[crop_dropdown, image_input, result_en, result_ur, result_state, download_file],
    )

if __name__ == '__main__':
    # default_concurrency_limit lets multiple users' Gemini calls run in
    # parallel instead of queuing one-at-a-time — these are I/O-bound network
    # waits, not local compute, so there's no CPU-tier reason to serialize them.
    demo.queue(default_concurrency_limit=10).launch(css=CUSTOM_CSS)