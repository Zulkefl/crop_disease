import os
import json
import re
import time

import pdfplumber
import gradio as gr
from google import genai
from google.genai import types
from google.genai.errors import ClientError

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
Determine whether the photo shows visible signs of disease, using ONLY the reference document provided
below. Do not use outside or general knowledge for this step — if something in the image doesn't match
anything described in the reference document, say so explicitly rather than guessing. If Step 1 found a
mismatch, SKIP this step entirely: leave has_disease false and the symptom/diagnosis fields empty, since
the <<CROP_NAME>> reference document does not apply to a different crop.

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
- disease_name_en / disease_name_ur: the exact disease name from the reference document, given in both
  English and natural, fluent Urdu (proper Urdu script, not Roman/transliterated Urdu). If has_disease is
  false, use "None - appears healthy" for _en and "کوئی بیماری نہیں - صحت مند" for _ur.
- symptoms_en: EXACTLY 3 short sentences describing the visible symptoms, drawn from the reference
  document. If has_disease is false, use an empty string.
- symptoms_ur: a natural, fluent Urdu translation of symptoms_en — proper grammar and word order for a
  Urdu-speaking farmer to read easily, not a literal word-for-word translation. Empty string if has_disease
  is false.
- crop_name_ur: the natural Urdu word for the crop itself (<<CROP_NAME>>), NOT the disease name — e.g.
  wheat -> گندم, rice -> چاول, cotton -> کپاس, maize -> مکئی, sugarcane -> گنا. Always include this field
  regardless of has_disease or image_matches_selected_crop.
- diagnosis_en: 2-3 short sentences with management/treatment steps, taken directly from the reference
  document. Never invent advice not in the document. Empty string if has_disease is false.
- diagnosis_ur: a natural, fluent Urdu translation of diagnosis_en, same rules as symptoms_ur.
- If image_matches_selected_crop is true but the photo is unclear, or shows something not covered in the
  reference document, set disease_name_en to "Not covered in reference document" (and a natural Urdu
  equivalent for disease_name_ur) and briefly explain why in diagnosis_en / diagnosis_ur.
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


def gradio_predict(crop_choice, image):
    if crop_choice not in ALL_CROPS:
        yield ('Please select a crop from the list before submitting.\n\n'
               'براہ کرم جمع کروانے سے پہلے فہرست سے فصل منتخب کریں۔')
        return

    if image is None:
        yield 'Please upload a photo of the crop.'
        return

    # Immediate feedback the moment Submit is clicked — the model call below
    # takes 10-20s, so without this the user has no confirmation the click
    # registered. This replaces itself with the real result once ready.
    yield ('⏳ Analyzing your photo — usually takes 10–20 seconds...\n\n'
           'آپ کی تصویر کا تجزیہ ہو رہا ہے — عام طور پر 10-20 سیکنڈ لگتے ہیں...')

    try:
        result = diagnose_crop_image(image, crop_choice)
    except ClientError as e:
        if getattr(e, 'code', None) == 429 or '429' in str(e):
            yield ('The service is getting a lot of requests right now. '
                   'Please wait a minute and try again.\n\n'
                   'زیادہ درخواستوں کی وجہ سے سروس مصروف ہے۔ براہ کرم ایک منٹ انتظار کریں اور دوبارہ کوشش کریں۔')
            return
        yield f'Something went wrong calling the model: {e}'
        return
    except Exception as e:
        yield f'Something went wrong calling the model: {e}'
        return

    if 'error' in result:
        yield f"Could not read a result. {result['error']}"
        return

    crop_name = result.get('detected_crop', crop_choice)
    crop_name_ur = result.get('crop_name_ur', crop_name)

    if not result.get('image_matches_selected_crop', True):
        likely_en = (result.get('likely_actual_crop_en') or '').strip()
        likely_ur = (result.get('likely_actual_crop_ur') or '').strip()
        if likely_en and likely_en.lower() not in ('', 'unclear'):
            yield f"""### ⚠️ Wrong Crop Selected?

This photo doesn't look like **{crop_name}** — it looks more like **{likely_en}**.

If **{likely_en}** is in the crop list above, select it and click Submit again. If it's not one of the \
supported crops, this app may not cover it yet.

---

### ⚠️ غلط فصل منتخب کی گئی؟

یہ تصویر **{crop_name_ur}** کی نہیں لگتی — یہ **{likely_ur or likely_en}** لگتی ہے۔

اگر **{likely_ur or likely_en}** اوپر فہرست میں موجود ہے تو اسے منتخب کریں اور دوبارہ جمع کروائیں۔ اگر یہ \
معاون فصلوں میں شامل نہیں تو ممکن ہے یہ ایپ ابھی اسے سپورٹ نہ کرتی ہو۔
"""
        else:
            yield f"""### ⚠️ Wrong Crop Selected?

This photo doesn't look like **{crop_name}**. Please double-check you selected the right crop and \
uploaded the correct photo, then click Submit again.

---

### ⚠️ غلط فصل منتخب کی گئی؟

یہ تصویر **{crop_name_ur}** کی نہیں لگتی۔ براہ کرم درست فصل منتخب کریں اور صحیح تصویر اپلوڈ کریں، پھر \
دوبارہ جمع کروائیں۔
"""
        return

    if not result.get('has_disease'):
        yield f"""### ✅ No Disease Detected — {crop_name} Appears Healthy

### ✅ کوئی بیماری نہیں ملی — {crop_name_ur} صحت مند ہے
"""
        return

    yield f"""### ⚠️ {result.get('disease_name_en', 'Unknown')}

**Detected crop:** {crop_name}

**Symptoms:**
{result.get('symptoms_en', 'n/a')}

**Diagnosis:**
{result.get('diagnosis_en', 'n/a')}

---

### ⚠️ {result.get('disease_name_ur', 'نامعلوم')}

**کاشت شدہ فصل:** {crop_name_ur}

**علامات:**
{result.get('symptoms_ur', 'دستیاب نہیں')}

**تشخیص:**
{result.get('diagnosis_ur', 'دستیاب نہیں')}
"""



demo = gr.Interface(
    fn=gradio_predict,
    inputs=[
        gr.Dropdown(choices=CROP_CHOICES, value=None,
                    label='Step 1: Select your crop (required) — اپنی فصل منتخب کریں'),
        gr.Image(type='pil', label='Step 2: Upload a photo of the crop — فصل کی تصویر اپلوڈ کریں'),
    ],
    outputs=gr.Markdown(label='Result'),
    title='Multi-Crop Disease Screener',
    description=(
        'First pick your crop from the list, then upload a photo, then click Submit. '
        'Supported crops (all document-grounded): Wheat, Rice, Sugercane, Cotton, Maize, '
        'Groundnut, Soybean, Sesamum, Safflower, Sunflower, Bajra, Chili, Jowar, Turmeric.'
    ),
)

if __name__ == '__main__':
    # default_concurrency_limit lets multiple users' Gemini calls run in
    # parallel instead of queuing one-at-a-time — these are I/O-bound network
    # waits, not local compute, so there's no CPU-tier reason to serialize them.
    demo.queue(default_concurrency_limit=10).launch()