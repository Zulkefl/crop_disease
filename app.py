import os
import json
import re
import time
import uuid
from datetime import datetime, timezone, timedelta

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

# Pakistan Standard Time (UTC+5, no DST) — used for the "Generated on"
# timestamp in the PDF report, since the server itself typically runs on
# UTC and farmers reading the report expect local Pakistan time.
PKT = timezone(timedelta(hours=5))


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
def generate_with_retry(max_retries=3, **kwargs):
    """Wraps client.models.generate_content with short backoff retries on
    429 (rate limit) and 503 (model temporarily overloaded — Gemini returns
    this during demand spikes) errors — smooths over brief traffic blips
    instead of failing the user's request on the first hiccup. Does not
    help once the daily quota is fully exhausted, or if the model stays
    overloaded past the last retry; those still surface as an error."""
    delay = 2
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(**kwargs)
        except ClientError as e:
            code = getattr(e, 'code', None)
            err_str = str(e)
            is_retryable = code in (429, 503) or '429' in err_str or '503' in err_str or 'UNAVAILABLE' in err_str
            if is_retryable and attempt < max_retries:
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

# Loader by dexter-st (uiverse.io/dexter-st/wicked-elephant-4), MIT licensed.
# Shown in the gr.HTML slot only while the model call is running.
LOADER_HTML = '''
<style>
.loader-wrapper { position: relative; display: flex; align-items: center; justify-content: center; height: 120px; width: auto; margin: 2rem; font-family: "Poppins", sans-serif; font-size: 1.6em; font-weight: 600; user-select: none; color: #fff; scale: 2; }
.loader { position: absolute; top: 0; left: 0; height: 100%; width: 100%; z-index: 1; background-color: transparent; mask: repeating-linear-gradient( 90deg, transparent 0, transparent 6px, black 7px, black 8px ); }
.loader::after { content: ""; position: absolute; top: 0; left: 0; width: 100%; height: 100%; background-image: radial-gradient(circle at 50% 50%, #ff0 0%, transparent 50%), radial-gradient(circle at 45% 45%, #f00 0%, transparent 45%), radial-gradient(circle at 55% 55%, #0ff 0%, transparent 45%), radial-gradient(circle at 45% 55%, #0f0 0%, transparent 45%), radial-gradient(circle at 55% 45%, #00f 0%, transparent 45%); mask: radial-gradient( circle at 50% 50%, transparent 0%, transparent 10%, black 25% ); animation: transform-animation 2s infinite alternate, opacity-animation 4s infinite; animation-timing-function: cubic-bezier(0.6, 0.8, 0.5, 1); }
@keyframes transform-animation { 0% { transform: translate(-55%); } 100% { transform: translate(55%); } }
@keyframes opacity-animation { 0%, 100% { opacity: 0; } 15% { opacity: 1; } 65% { opacity: 0; } }
.loader-letter { display: inline-block; opacity: 0; animation: loader-letter-anim 4s infinite linear; z-index: 2; }
.loader-letter:nth-child(1) { animation-delay: 0.1s; }
.loader-letter:nth-child(2) { animation-delay: 0.205s; }
.loader-letter:nth-child(3) { animation-delay: 0.31s; }
.loader-letter:nth-child(4) { animation-delay: 0.415s; }
.loader-letter:nth-child(5) { animation-delay: 0.521s; }
.loader-letter:nth-child(6) { animation-delay: 0.626s; }
.loader-letter:nth-child(7) { animation-delay: 0.731s; }
.loader-letter:nth-child(8) { animation-delay: 0.837s; }
.loader-letter:nth-child(9) { animation-delay: 0.942s; }
.loader-letter:nth-child(10) { animation-delay: 1.047s; }
@keyframes loader-letter-anim { 0% { opacity: 0; } 5% { opacity: 1; text-shadow: 0 0 4px #fff; transform: scale(1.1) translateY(-2px); } 20% { opacity: 0.2; } 100% { opacity: 0; } }
</style>
<div class="loader-wrapper">
  <span class="loader-letter">G</span>
  <span class="loader-letter">e</span>
  <span class="loader-letter">n</span>
  <span class="loader-letter">e</span>
  <span class="loader-letter">r</span>
  <span class="loader-letter">a</span>
  <span class="loader-letter">t</span>
  <span class="loader-letter">i</span>
  <span class="loader-letter">n</span>
  <span class="loader-letter">g</span>
  <div class="loader"></div>
</div>
'''

# Custom styling: pulls in a proper Nastaliq webfont for on-screen Urdu (this
# is independent from the PDF font — the browser renders this one, fpdf
# renders its own embedded .ttf) and Libre Baskerville for the English side,
# and makes the three equal-size buttons and the RTL result column behave.
CUSTOM_CSS = '''
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Libre+Baskerville:ital,wght@0,400;0,700;1,400&display=swap');

/* Make the page scrollbar wide, visible, and themed (green, matching the
   crop selector / photo box accent) instead of the thin/near-invisible
   default. Broadened to every element (not just html/body) since on
   Hugging Face the app actually renders inside an iframe on the Space's
   "App" tab — the real scrolling container inside that iframe may be
   .gradio-container or another wrapper div rather than body itself,
   depending on Gradio's version, so this targets whichever one it is. */
*, html, body, .gradio-container {
    scrollbar-width: auto;
    scrollbar-color: #7cb342 #1a1a1a;
}
*::-webkit-scrollbar {
    width: 14px;
    height: 14px;
}
*::-webkit-scrollbar-track {
    background: #1a1a1a;
}
*::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #8fc957, #6a9e3a);
    border-radius: 8px;
    border: 3px solid #1a1a1a;
}
*::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(180deg, #a5d76e, #7cb342);
}

/* Force an actual internal scroll area instead of letting the app just
   grow taller forever to fit its content. Hugging Face's "App" tab embeds
   this app in an iframe that auto-resizes to the content's full height —
   which means there is normally nothing to scroll *inside* the iframe at
   all, and the real scrolling happens on HF's outer page instead (whose
   scrollbar our CSS cannot reach or restyle, since it belongs to a
   different, un-styleable document). Pinning html/body/.gradio-container
   to the viewport height and forcing overflow-y here keeps the app itself
   the thing that scrolls, so the themed scrollbar above actually has
   somewhere to appear. */
html, body {
    height: 100vh !important;
    max-height: 100vh !important;
    overflow-y: auto !important;
}
.gradio-container {
    height: 100vh !important;
    max-height: 100vh !important;
    overflow-y: auto !important;
}

/* Libre Baskerville across the English-facing UI — title, description,
   step labels, buttons, and the English result column. Noto Nastaliq Urdu
   is chained as a fallback: browsers automatically use the next font in
   the stack for characters the first font has no glyphs for, so any Urdu
   text sitting inside an otherwise-English label (crop dropdown options,
   Step 2's "— فصل کی تصویر..." label, etc.) renders in proper Nastaliq
   without needing to split every string into separate HTML spans. */
.gradio-container,
.gradio-container h1,
.gradio-container h2,
.gradio-container p,
.gradio-container label,
.gradio-container button,
.gradio-container input,
.gradio-container select,
.gradio-container li,
.gradio-container ul {
    font-family: 'Libre Baskerville', 'Noto Nastaliq Urdu', Georgia, serif;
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
/* Same earthy-green treatment as the crop selector, so the upload box
   reads as part of the same deliberate palette rather than a leftover
   default-gray Gradio widget. */
#crop-image-box {
    border: 2px solid #7cb342 !important;
    border-radius: 10px !important;
    box-shadow: 0 0 0 3px rgba(124, 179, 66, 0.18) !important;
    background: linear-gradient(135deg, #2b3d2a, #1f2e1e) !important;
}
#crop-image-box:hover,
#crop-image-box:focus-within {
    border-color: #a5d76e !important;
    box-shadow: 0 0 0 5px rgba(124, 179, 66, 0.32) !important;
}
#crop-image-box .label-wrap,
#crop-image-box [data-testid="block-label"] {
    background: linear-gradient(135deg, #2b3d2a, #24331f) !important;
    color: #f3f3f3 !important;
    border-bottom: 1px solid #7cb342 !important;
}
#crop-image-box .upload-container,
#crop-image-box .image-container {
    background: transparent !important;
}

/* Step 1 crop selector: narrower and centered instead of stretching full
   width, with a custom bilingual label matching the font split used
   everywhere else (Baskerville for English, Nastaliq for Urdu). */
#crop-select-wrap {
    max-width: 480px;
    margin: 0 auto 10px auto;
}
.field-label {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 4px;
    font-weight: 600;
    font-size: 0.95rem;
    margin-bottom: 6px;
    color: #e5e5e5;
}
.field-label-en {
    font-family: 'Libre Baskerville', Georgia, serif;
    direction: ltr;
}
.field-label-ur {
    font-family: 'Noto Nastaliq Urdu', serif;
    direction: rtl;
    font-size: 1.05rem;
}

/* Make the crop dropdown itself unmistakably clickable: pointer cursor
   everywhere over it, a warm earthy accent (fits the agriculture theme)
   instead of plain gray, an always-on soft glow so it draws the eye as the
   first required action, and a brighter glow on hover/focus. Selectors are
   deliberately broad/redundant since Gradio's internal class names differ
   across versions — the goal is to hit whichever wrapper is actually there. */
#crop-select-wrap,
#crop-select-wrap * {
    cursor: pointer !important;
}
#crop-select-wrap input {
    cursor: pointer !important;
}
#crop-select-wrap > div,
#crop-select-wrap .wrap,
#crop-select-wrap .wrap-inner,
#crop-select-wrap .container,
#crop-select-wrap select {
    background: linear-gradient(135deg, #2b3d2a, #1f2e1e) !important;
    border: 2px solid #7cb342 !important;
    border-radius: 10px !important;
    box-shadow: 0 0 0 3px rgba(124, 179, 66, 0.18) !important;
    min-height: 0 !important;
    transition: box-shadow 0.2s ease, border-color 0.2s ease, transform 0.15s ease;
}
#crop-select-wrap:hover > div,
#crop-select-wrap:hover .wrap,
#crop-select-wrap:focus-within > div,
#crop-select-wrap:focus-within .wrap {
    border-color: #a5d76e !important;
    box-shadow: 0 0 0 5px rgba(124, 179, 66, 0.32) !important;
}
#crop-select-wrap input {
    font-size: 1.05rem !important;
    padding: 5px 14px !important;
    color: #f3f3f3 !important;
}
#crop-select-wrap ul,
#crop-select-wrap ul li {
    cursor: pointer !important;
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


def format_model_busy():
    en = english_block(
        '<div>The diagnosis model is temporarily overloaded on Google\'s end. Please wait a moment '
        'and click Submit again.</div>'
    )
    ur = urdu_block(
        '<div>تشخیصی ماڈل عارضی طور پر زیادہ بوجھ کا شکار ہے۔ براہ کرم تھوڑی دیر انتظار کریں اور '
        'دوبارہ جمع کروائیں۔</div>'
    )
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
    """Fallback only, used when the real HarfBuzz shaping engine isn't
    available (see _enable_urdu_shaping below). This manual reshape/bidi
    approach maps Urdu text onto Arabic presentation-form codepoints, but
    Nastaliq fonts rely heavily on OpenType ligature substitution rather
    than those codepoints being present directly in the font's cmap — so
    with this fallback most Nastaliq glyphs come out missing/blank. It's
    kept only so the PDF still generates instead of crashing."""
    if not text:
        return ''
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


def _enable_urdu_shaping(pdf):
    """Turns on fpdf2's real (HarfBuzz-based) text shaping engine for the
    Urdu/Nastaliq section, so the font's own ligature and joining rules are
    used — the same rendering path a browser uses, which is why the Urdu
    text already looks correct on the web page but not in the PDF. Requires
    the `uharfbuzz` package (add it to requirements.txt); if it isn't
    installed this quietly returns False so the caller can fall back to the
    older manual-reshaping method instead of crashing the report."""
    try:
        pdf.set_text_shaping(use_shaping_engine=True, direction='rtl', script='arab', language='urd')
        return True
    except Exception:
        return False


def urdu_text_for_pdf(text, shaping_enabled):
    """Returns text ready to hand to fpdf's multi_cell for the Urdu section.
    With the HarfBuzz shaping engine enabled, fpdf2 handles reshaping and
    bidi reordering itself, so the raw logical-order string is correct.
    Without it, fall back to the manual reshape/bidi pass."""
    if shaping_enabled:
        return text
    return shape_urdu_for_pdf(text)


def _slugify_for_filename(text, max_len=60):
    """Turns a crop/disease name into a filesystem- and browser-safe chunk
    for the downloaded PDF's filename, e.g. 'Stem/black rust' -> 'Stem_black_rust'."""
    text = (text or '').strip()
    text = re.sub(r'[^\w\s-]', '', text, flags=re.UNICODE)
    text = re.sub(r'[\s-]+', '_', text).strip('_')
    return text[:max_len] or 'report'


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

    # Pulled up front (not just where the English/Urdu body sections build
    # their text) so the disease name is available for the header too.
    disease_en = result.get('disease_name_en', 'n/a')
    disease_ur = result.get('disease_name_ur', '')
    symptoms_en = result.get('symptoms_en', '')
    symptoms_ur = result.get('symptoms_ur', '')
    diagnosis_en = result.get('diagnosis_en', '')
    diagnosis_ur = result.get('diagnosis_ur', '')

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
    pdf.cell(0, 6, datetime.now(PKT).strftime('Generated on %Y-%m-%d %H:%M PKT'), ln=True, align='C')
    pdf.ln(4)
    pdf.set_draw_color(200, 200, 200)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(6)

    pdf.set_text_color(20, 20, 20)
    pdf.set_font(en_font, 'B', 12)
    pdf.cell(0, 8, f'Crop: {crop_choice}', ln=True)

    # Disease name surfaced right in the header, not just buried in the
    # English section further down, so it's visible at a glance.
    pdf.set_font(en_font, 'B', 13)
    pdf.set_text_color(20, 90, 50)
    pdf.cell(0, 8, f'Disease: {disease_en}', ln=True)
    pdf.set_text_color(20, 20, 20)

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

    # --- English section -------------------------------------------------
    pdf.set_font(en_font, 'B', 14)
    pdf.set_text_color(20, 90, 50)
    pdf.cell(0, 9, 'English', ln=True)

    pdf.set_font(en_font, 'B', 12)
    pdf.set_text_color(20, 20, 20)
    pdf.multi_cell(0, 7, f'Disease: {disease_en}')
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
        shaping_enabled = _enable_urdu_shaping(pdf)

        pdf.set_font('Urdu', '', 13)
        pdf.set_text_color(20, 20, 20)
        pdf.multi_cell(0, 9, urdu_text_for_pdf(f'بیماری: {disease_ur}', shaping_enabled), align='R')
        pdf.ln(1)

        if symptoms_ur:
            pdf.set_font('Urdu', '', 12)
            pdf.multi_cell(0, 8, urdu_text_for_pdf(f'علامات: {symptoms_ur}', shaping_enabled), align='R')
            pdf.ln(1)

        if diagnosis_ur:
            pdf.set_font('Urdu', '', 12)
            pdf.multi_cell(0, 8, urdu_text_for_pdf(f'تشخیص: {diagnosis_ur}', shaping_enabled), align='R')

        if not shaping_enabled:
            pdf.ln(2)
            pdf.set_font(en_font, 'I', 8.5)
            pdf.set_text_color(150, 40, 40)
            pdf.multi_cell(
                0, 5,
                "Note: install 'uharfbuzz' (pip install uharfbuzz, or add it to requirements.txt) "
                'for correctly-shaped Nastaliq text above.'
            )
    else:
        pdf.set_font(en_font, 'I', 9.5)
        pdf.set_text_color(150, 40, 40)
        pdf.multi_cell(
            0, 6,
            'Urdu font not found (expected fonts/NotoNastaliqUrdu-Regular.ttf in the app repo) — '
            'Urdu text was left out of this PDF. Add the font file to enable it.'
        )

    # Report filename is the crop + disease name (not a bare timestamp), so
    # the file a farmer downloads is self-explanatory, e.g.
    # "Groundnut_Early_Leaf_Spot.pdf". The timestamp+uuid instead lives in an
    # invisible parent directory purely to keep concurrent reports from
    # colliding on disk.
    report_dir = os.path.join(REPORTS_DIR, f'{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}')
    os.makedirs(report_dir, exist_ok=True)
    crop_slug = _slugify_for_filename(crop_choice)
    disease_slug = _slugify_for_filename(disease_en)
    out_path = os.path.join(report_dir, f'{crop_slug}_{disease_slug}.pdf')
    pdf.output(out_path)
    return out_path


def on_download_click(state):
    # download_btn is a gr.DownloadButton: whatever path we return here is
    # sent straight to the browser as a download the moment this click
    # handler resolves — no separate "Your report" row to click through.
    if not state or not state.get('result') or not state.get('image'):
        gr.Warning('Please diagnose a photo first, then download the report.')
        return gr.update(value=None)
    try:
        pdf_path = build_pdf_report(
            state['result'], state['image'], state['crop_choice'], state['crop_name_ur']
        )
    except Exception as e:
        gr.Warning(f'Could not build the PDF report: {e}')
        return gr.update(value=None)
    return gr.update(value=pdf_path)


# ---------------------------------------------------------------------------
# Main prediction handler
# ---------------------------------------------------------------------------
def gradio_predict(crop_choice, image):
    if crop_choice not in ALL_CROPS:
        en, ur = format_crop_not_selected()
        yield en, ur, None
        return

    if image is None:
        en, ur = format_no_image()
        yield en, ur, None
        return

    # Show the loader animation on BOTH sides the instant Submit is clicked —
    # the model call below takes 10-20s, so without this the user has no
    # confirmation the click registered.
    yield LOADER_HTML, LOADER_HTML, None

    try:
        result = diagnose_crop_image(image, crop_choice)
    except ClientError as e:
        code = getattr(e, 'code', None)
        err_str = str(e)
        if code == 429 or '429' in err_str:
            en, ur = format_rate_limited()
            yield en, ur, None
            return
        if code == 503 or '503' in err_str or 'UNAVAILABLE' in err_str:
            en, ur = format_model_busy()
            yield en, ur, None
            return
        en, ur = format_generic_error(e)
        yield en, ur, None
        return
    except Exception as e:
        en, ur = format_generic_error(e)
        yield en, ur, None
        return

    if 'error' in result:
        en, ur = format_unreadable_result(result['error'])
        yield en, ur, None
        return

    crop_name = result.get('detected_crop', crop_choice)
    crop_name_ur = result.get('crop_name_ur', crop_name)

    if not result.get('image_matches_selected_crop', True):
        likely_en = (result.get('likely_actual_crop_en') or '').strip()
        likely_ur = (result.get('likely_actual_crop_ur') or '').strip()
        en, ur = format_mismatch(crop_name, crop_name_ur, likely_en, likely_ur)
        yield en, ur, None
        return

    if not result.get('has_disease'):
        en, ur = format_healthy(crop_name, crop_name_ur)
        state = {'result': result, 'image': image, 'crop_choice': crop_choice, 'crop_name_ur': crop_name_ur}
        yield en, ur, state
        return

    en, ur = format_disease(result, crop_name, crop_name_ur)
    state = {'result': result, 'image': image, 'crop_choice': crop_choice, 'crop_name_ur': crop_name_ur}
    yield en, ur, state


with gr.Blocks(title='Multi-Crop Disease Screener', fill_width=False) as demo:
    gr.Markdown('# Multi-Crop Disease Screener')
    gr.Markdown(
        'First pick your crop from the list, then upload a photo, then click Submit. '
        'Supported crops (all document-grounded): Wheat, Rice, Sugercane, Cotton, Maize, '
        'Groundnut, Soybean, Sesamum, Safflower, Sunflower, Bajra, Chili, Jowar, Turmeric.'
    )

    with gr.Column(elem_id='crop-select-wrap'):
        gr.HTML(
            '<div class="field-label">'
            '<span class="field-label-en">Step 1: Select your crop (required)</span>'
            '<span class="field-label-ur"> اپنی فصل منتخب کریں</span>'
            '</div>'
        )
        crop_dropdown = gr.Dropdown(choices=CROP_CHOICES, value=None, show_label=False)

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
        # DownloadButton (not a plain Button + gr.File row): clicking it runs
        # on_download_click, and as soon as that returns a file path the
        # browser downloads it immediately — no separate "Your report" line
        # to click through afterwards.
        download_btn = gr.DownloadButton('⬇️ Download PDF Report', size='lg')

    result_state = gr.State(None)

    submit_btn.click(
        fn=gradio_predict,
        inputs=[crop_dropdown, image_input],
        outputs=[result_en, result_ur, result_state],
    )
    download_btn.click(
        fn=on_download_click,
        inputs=[result_state],
        outputs=[download_btn],
    ).then(
        # gr.DownloadButton has a well-known quirk: the click that runs the
        # Python function and the click that actually starts the browser
        # download are treated as two separate events — so without this,
        # the FIRST click only prepares the file (nothing downloads yet)
        # and the user has to click a SECOND time to get the file, since by
        # then the button's underlying <a download> link is finally ready.
        # This .then() step runs right after the file value above has been
        # applied to the page, and immediately fires that same download
        # link programmatically — so one real click is all it takes.
        fn=None,
        inputs=None,
        outputs=None,
        js="""
        () => {
            const links = document.querySelectorAll('a[download]');
            if (links.length) {
                links[links.length - 1].click();
            }
        }
        """,
    )
    clear_btn.click(
        fn=lambda: (None, None, '', '', None, gr.update(value=None)),
        inputs=[],
        outputs=[crop_dropdown, image_input, result_en, result_ur, result_state, download_btn],
    )

if __name__ == '__main__':
    # default_concurrency_limit lets multiple users' Gemini calls run in
    # parallel instead of queuing one-at-a-time — these are I/O-bound network
    # waits, not local compute, so there's no CPU-tier reason to serialize them.
    demo.queue(default_concurrency_limit=10).launch(css=CUSTOM_CSS)