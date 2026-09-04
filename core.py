"""
core.py -- shared crop-diagnosis business logic.

This module has NO Gradio and NO FastAPI code in it. It is imported by:
  - app.py  (the existing Gradio web UI / Space demo)
  - api.py  (the REST API for the mobile app)

Keeping this logic in one place means the Gemini prompt, the PDF report
layout, and the TTS generation only exist once -- the UI and the API can
never drift apart or duplicate a bug fix.
"""
import functools
import json
import logging
import os
import re
import time
import uuid
import warnings
from datetime import datetime, timedelta, timezone

import asyncio
import edge_tts
import pdfplumber
from fpdf import FPDF
from google import genai
from google.genai import types
from google.genai.errors import ClientError
from pydantic import BaseModel

# Suppress pdfminer font warnings in container logs
logging.getLogger('pdfminer').setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config & References
# ---------------------------------------------------------------------------
PDF_CROPS = {
    'Bajra': 'reference_docs/bajra_diseases_field_guide.pdf',
    'Barley': 'reference_docs/Barley-Disease-plantvillage.pdf',
    'Chili': 'reference_docs/chili_diseases_field_guide.pdf',
    'Coriander': 'reference_docs/Criander-disease-PlantVillage.pdf',
    'Cotton': 'reference_docs/15-17-Diseases-of-Cotton.pdf',
    'Gram': 'reference_docs/Gram-Disease-PLantVillage.pdf',
    'Groundnut': 'reference_docs/groundnut_disease_diagnostic_guide.pdf',
    'Jowar': 'reference_docs/jowar_crop_diseases_guide.pdf',
    'Maize': 'reference_docs/10-11-Diseases-of-Maize.pdf',
    'Mustard': 'reference_docs/Mustard-Diseases-PlantVillage.pdf',
    'Oilseed': 'reference_docs/24-28-Diseases-of-Oil-Seed.pdf',
    'Onion': 'reference_docs/Onion-Disease-Plantvillage.pdf',
    'Potato': 'reference_docs/Potato-Disease-plantvillage.pdf',
    'Rice': 'reference_docs/2-6-Diseases-of-Rice.pdf',
    'Safflower': 'reference_docs/24-28-Diseases-of-safflower.pdf',
    'Sesamum': 'reference_docs/22-12--Diseases-of-Sesamum.pdf',
    'Soybean': 'reference_docs/Soybean-diseasePlantVillage.pdf',
    'Sugarcane': 'reference_docs/18-21-Diseases-of-Sugarcane.pdf',
    'Sunflower': 'reference_docs/Diseases_of_Sunflower_Guide.pdf',
    'Tobacco': 'reference_docs/Tobacco-disease-PlantVillage.pdf',
    'Tomato': 'reference_docs/Tomato-Disease-PlantVillage.pdf',
    'Turmeric': 'reference_docs/turmeric_diseases_field_guide.pdf',
    'Wheat': 'reference_docs/7-9-Diseases-of-Wheat.pdf',
}

CROP_SEASON = {
    'Bajra': 'Kharif',
    'Barley': 'Rabi',
    'Chili': 'Kharif',
    'Coriander': 'Rabi',
    'Cotton': 'Kharif',
    'Gram': 'Rabi',
    'Groundnut': 'Kharif',
    'Jowar': 'Kharif',
    'Maize': 'Kharif',
    'Mustard': 'Rabi',
    'Oilseed': 'Kharif',
    'Onion': 'Rabi',
    'Potato': 'Rabi',
    'Rice': 'Kharif',
    'Safflower': 'Kharif',
    'Sesamum': 'Kharif',
    'Soybean': 'Kharif',
    'Sugarcane': 'Kharif',
    'Sunflower': 'Kharif',
    'Tobacco': 'Rabi',
    'Tomato': 'Rabi',
    'Turmeric': 'Kharif',
    'Wheat': 'Rabi',
}

ALL_CROPS = sorted(list(PDF_CROPS.keys()))
MODEL = 'gemini-3.6-flash'

client = genai.Client(api_key=os.environ.get('GEMINI_API_KEY', ''))

FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')
URDU_FONT_PATH = os.path.join(FONTS_DIR, 'NotoNastaliqUrdu-Regular.ttf')
BASKERVILLE_REGULAR_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Regular.ttf')
BASKERVILLE_BOLD_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Bold.ttf')

REPORTS_DIR = '/tmp/crop_disease_reports'
os.makedirs(REPORTS_DIR, exist_ok=True)
LOG_PATH = '/tmp/crop_disease_reports/diagnosis_log.jsonl'

PKT = timezone(timedelta(hours=5))

VOICE_EN = "en-US-AvaNeural"
VOICE_UR = "ur-PK-UzmaNeural"
def generate_speech(text: str, voice: str, filepath: str):
    async def _generate():
        communicate = edge_tts.Communicate(text, voice, rate="-5%")
        await communicate.save(filepath)

    try:
        asyncio.run(_generate())
        return filepath
    except Exception as e:
        print(f"TTS Generation Error ({voice}): {e}")
        return None
def create_tts_audio(text, lang='en'):
    if not text or not text.strip():
        return None
    
    selected_voice = VOICE_UR if lang == 'ur' else VOICE_EN
    filepath = os.path.join(REPORTS_DIR, f"tts_{lang}_{uuid.uuid4().hex[:8]}.mp3")
    
    return generate_speech(text.strip(), selected_voice, filepath)
def log_diagnosis(crop_choice, result):
    try:
        entry = {
            'timestamp': datetime.now(PKT).isoformat(),
            'crop_choice': crop_choice,
            'result': result,
        }
        with open(LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    except Exception:
        pass
def extract_pdf_text(pdf_path):
    all_text = []
    if not os.path.isfile(pdf_path):
        return ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                if text:
                    all_text.append(f'--- Page {page_num} ---\n{text}')
    except Exception as e:
        print(f"PDF Parsing Warning ({pdf_path}): {e}")
        return ""
    return '\n\n'.join(all_text)

def load_reference_text(path):
    if not os.path.isfile(path):
        return ""
    if path.lower().endswith('.txt'):
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    return extract_pdf_text(path)

@functools.lru_cache(maxsize=None)
def get_crop_reference(crop_name: str) -> str:
    # Cached after first use per crop -- avoids re-parsing the same PDF
    # with pdfplumber on every single diagnosis request.
    path = PDF_CROPS.get(crop_name)
    if path and os.path.isfile(path):
        return load_reference_text(path)
    return ""
SYSTEM_PROMPT_TEMPLATE = '''You are an expert plant pathologist examining a photo submitted as a <<CROP_NAME>> crop photo.

STEP 1 -- Crop Identity Check:
Determine whether the photo plausibly shows a <<CROP_NAME>> plant. Only flag a mismatch if reasonably confident.

STEP 2 -- Field Diagnostic & Analysis (ONLY if Step 1 found no mismatch):
Examine the image carefully for visible disease symptoms using strictly verified facts from the reference document below.

CRITICAL URDU TERMINOLOGY INSTRUCTIONS:
- STRICTLY FORBIDDEN: Do NOT use phonetic English transliteration in any Urdu fields (e.g., NEVER write "لیف اسکیالڈ" for Leaf Scald, "بلاسٹ" for Blast, "کینکر" for Canker, or "مائکروڈوچیم" for Microdochium).
- ALWAYS use authentic, native agricultural Urdu terms used by Pakistani farmers and local agricultural departments.
  Examples of proper terminology:
  * Leaf Scald -> چاول کے پتے کا جھلساؤ / پتے کا سڑن
  * Rice Blast -> چاول کا بلاسٹ / دھان کا جھلساؤ
  * Brown Spot -> بھورے دھبے
  * Bacterial Leaf Blight -> بیکٹیریائی پتے کا جھلساؤ
  * Sheath Blight -> غلاف کا جھلساؤ
  * Smut -> کنگری / کاجلیا
  * Rust -> رتاوا / رتوآ
  * Powdery Mildew -> سفید فپھوندی
- Write symptoms, root causes, and practical remedies in fluent, natural agricultural Urdu using local measurements and farming vocabulary.

OUTPUT INSTRUCTIONS FOR DIAGNOSIS:
1. Crop Name: State the standard crop name in English and authentic Urdu script.
2. Disease Name: Identify the exact plant disease in English and its standard native agricultural Urdu name.
3. Symptoms: Provide a clear, detailed description of observable field symptoms in English and natural Urdu.
4. Diagnosis: Explain the underlying cause and likely prognosis of the disease (why it happens, how it spreads, what happens if untreated) in English and natural Urdu. Do NOT include treatment steps here.
5. Management: Provide clear, practical, step-by-step field management and treatment guidance (e.g. recommended fungicide/pesticide class, cultural practices, prevention for future seasons, local measurements/dosage where relevant) that a Pakistani farmer can act on immediately, in English and natural agricultural Urdu.
6. Source Reference: State the reference PDF document path or name used to verify symptoms and remedies (used internally for records; not shown to the farmer).

REFERENCE DOCUMENT:
<<REFERENCE_TEXT>>
'''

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
    management_en: str
    management_ur: str
    source_ref: str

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
    if pil_image is None:
        return pil_image
    if max(pil_image.size) > max_dim:
        pil_image = pil_image.copy()
        pil_image.thumbnail((max_dim, max_dim))
    return pil_image

def diagnose_crop_image(pil_image, crop_name):
    pil_image = resize_for_api(pil_image)
    ref_text = get_crop_reference(crop_name)
    system_prompt = build_system_prompt(crop_name, ref_text)
    
    response = generate_with_retry(
        model=MODEL,
        contents=[f'Examine this {crop_name.lower()} photo and return the JSON described.', pil_image],
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=1000,
            response_mime_type='application/json',
            response_schema=DiagnosisSchema,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
        ),
    )
    result = parse_json_response(response.text)
    if 'error' not in result:
        result['detected_crop'] = crop_name
        if not result.get('source_ref'):
            result['source_ref'] = PDF_CROPS.get(crop_name, 'N/A')
    return result
CROP_NAME_UR = {
    'Bajra': 'باجرہ',
    'Barley': 'جؤ',
    'Chili': 'مرچ',
    'Coriander': 'دھنیا',
    'Cotton': 'کپاس',
    'Gram': 'چنا',
    'Groundnut': 'مونگ پھلی',
    'Jowar': 'جوار',
    'Maize': 'مکئی',
    'Mustard': 'سرسوں',
    'Oilseed': 'روغنی بیج',
    'Onion': 'پیاز',
    'Potato': 'آلو',
    'Rice': 'چاول',
    'Safflower': 'کسم',
    'Sesamum': 'تل',
    'Soybean': 'سویابین',
    'Sugarcane': 'گنا',
    'Sunflower': 'سورج مکھی',
    'Tobacco': 'تمباکو',
    'Tomato': 'ٹماٹر',
    'Turmeric': 'ہلدی',
    'Wheat': 'گندم',
}
def build_summary_text(result, crop_name, crop_name_ur):
    """
    Build the plain-language bilingual summary text used for the spoken
    audio narration. This is the single source of truth for that text --
    both app.py (Gradio's audio player) and api.py (/api/audio) call this,
    so the two front-ends can never say something different for the same
    diagnosis.
    """
    if not result.get('image_matches_selected_crop', True):
        likely_en = result.get('likely_actual_crop_en')
        en_text = (
            f"Mismatch detected. Selected crop is {crop_name}. However, the "
            f"uploaded photo does not match {crop_name}. It appears to show "
            f"{likely_en or 'a different crop'}."
        )
        ur_text = (
            f"غیر متعلقہ تصویر۔ منتخب کردہ فصل {crop_name_ur} ہے۔ یہ تصویر "
            f"{crop_name_ur} کی معلوم نہیں ہوتی۔"
        )
        return en_text, ur_text

    if not result.get('has_disease', False):
        en_text = (
            f"Healthy Crop. Crop: {crop_name}. The uploaded photo shows no "
            f"visible signs of disease or infection."
        )
        ur_text = (
            f"صحت مند فصل۔ فصل: {crop_name_ur}۔ اپلوڈ کی گئی تصویر میں بیماری "
            f"کی کوئی علامات ظاہر نہیں ہوئی ہیں۔"
        )
        return en_text, ur_text

    disease_en = result.get('disease_name_en', 'Unknown')
    disease_ur = result.get('disease_name_ur', 'نامعلوم')
    en_text = (
        f"Crop: {crop_name}. Disease: {disease_en}. "
        f"Symptoms: {result.get('symptoms_en', '')}. "
        f"Real-life Diagnosis: {result.get('diagnosis_en', '')}. "
        f"Management: {result.get('management_en', '')}"
    )
    ur_text = (
        f"فصل: {crop_name_ur}۔ بیماری: {disease_ur}۔ "
        f"علامات: {result.get('symptoms_ur', '')}۔ "
        f"تشخیص: {result.get('diagnosis_ur', '')}۔ "
        f"انتظام و علاج: {result.get('management_ur', '')}"
    )
    return en_text, ur_text

def format_urdu_pdf_text(text: str) -> str:
    # IMPORTANT: do NOT reshape/bidi-reorder here. NotoNastaliqUrdu (like most
    # modern Nastaliq/OpenType Arabic fonts) has no glyphs at all for the
    # legacy Arabic "Presentation Forms" codepoints that arabic_reshaper
    # produces -- that is why Urdu text was rendering blank/garbled even
    # after fixing the font selection. fpdf2's own text-shaping engine
    # (enabled via pdf.set_text_shaping(True), see build_pdf_report) performs
    # the real contextual joining + right-to-left ordering itself, and it
    # expects the original, un-reshaped, logical-order text.
    return text or ""

class ProfessionalPDFReport(FPDF):
    def header(self):
        self.set_draw_color(46, 64, 50)
        self.set_line_width(0.8)
        self.rect(8, 8, 194, 281)
        self.set_line_width(0.2)
        self.rect(9.5, 9.5, 191, 278)

    def footer(self):
        self.set_y(-18)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(120, 120, 120)
        self.cell(
            0,
            10,
            f'Page {self.page_no()}  |  AI Crop Health Diagnostic System Report',
            align='C',
        )

def build_pdf_report(result, pil_image, crop_name, crop_name_ur):
    pdf = ProfessionalPDFReport(format='A4')
    pdf.set_margins(14, 14, 14)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    en_font = 'Helvetica'
    if os.path.isfile(BASKERVILLE_REGULAR_PATH):
        try:
            pdf.add_font('Baskerville', '', BASKERVILLE_REGULAR_PATH)
            pdf.add_font(
                'Baskerville',
                'B',
                BASKERVILLE_BOLD_PATH
                if os.path.isfile(BASKERVILLE_BOLD_PATH)
                else BASKERVILLE_REGULAR_PATH,
            )
            en_font = 'Baskerville'
        except Exception:
            en_font = 'Helvetica'

    has_urdu_font = False
    if os.path.isfile(URDU_FONT_PATH):
        try:
            pdf.add_font('UrduFont', '', URDU_FONT_PATH)
            # Real OpenType shaping (HarfBuzz, via the "uharfbuzz" pip
            # package) is required for Nastaliq's contextual letterforms and
            # correct right-to-left ordering -- without this, Urdu renders
            # blank regardless of which font is selected. has_urdu_font is
            # only set once this succeeds, so a missing uharfbuzz install
            # falls back to skipping the Urdu section instead of silently
            # printing blank/broken text again.
            pdf.set_text_shaping(True)
            has_urdu_font = True
        except Exception as e:
            print(f'Urdu Font Load Error: {e}')

    gen_time = datetime.now(PKT).strftime('%B %d, %Y - %I:%M %p PKT')
    disease_en = result.get(
        'disease_name_en',
        'Healthy' if not result.get('has_disease') else 'Unknown',
    )
    disease_ur = result.get(
        'disease_name_ur',
        'صحت مند' if not result.get('has_disease') else 'نامعلوم',
    )

    pdf.set_fill_color(27, 36, 30)
    pdf.rect(12, 12, 186, 22, 'F')

    pdf.set_xy(12, 15)
    pdf.set_text_color(129, 199, 132)
    pdf.set_font(en_font, 'B', 15)
    pdf.cell(186, 7, 'CROP HEALTH DIAGNOSTIC REPORT', ln=True, align='C')

    pdf.set_font(en_font, '', 8.5)
    pdf.set_text_color(180, 200, 185)
    pdf.cell(186, 5, f'Generated On: {gen_time}', ln=True, align='C')
    pdf.ln(8)

    start_y = pdf.get_y()

    if pil_image:
        temp_img_path = os.path.join(
            REPORTS_DIR, f'temp_{uuid.uuid4().hex}.jpg'
        )
        pil_image.save(temp_img_path)

        img_x, img_y, img_w, img_h = 14, start_y, 58, 58

        pdf.set_fill_color(240, 244, 241)
        pdf.set_draw_color(46, 64, 50)
        pdf.set_line_width(0.4)
        pdf.rect(img_x - 1, img_y - 1, img_w + 2, img_h + 2, 'DF')

        pdf.image(temp_img_path, x=img_x, y=img_y, w=img_w, h=img_h)

        try:
            os.remove(temp_img_path)
        except Exception:
            pass

        text_x = 78
    else:
        text_x = 14

    pdf.set_xy(text_x, start_y)
    pdf.set_text_color(46, 77, 52)
    pdf.set_font(en_font, 'B', 11)
    pdf.cell(0, 6, 'SUMMARY METADATA', ln=True)
    pdf.set_draw_color(46, 77, 52)
    pdf.set_line_width(0.3)
    pdf.line(text_x, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(3)

    pdf.set_text_color(30, 30, 30)

    # Crop Name row -- English label/value use en_font, Urdu name uses
    # UrduFont so the Urdu glyphs actually render instead of coming out
    # blank (the previous version drew the whole line in en_font, which
    # has no Urdu glyphs).
    pdf.set_x(text_x)
    pdf.set_font(en_font, 'B', 9.5)
    pdf.write(6, 'Crop Name: ')
    pdf.set_font(en_font, '', 9.5)
    pdf.write(6, f'{crop_name} (')
    if has_urdu_font:
        pdf.set_font('UrduFont', '', 10.5)
        pdf.write(6, format_urdu_pdf_text(crop_name_ur))
    else:
        pdf.set_font(en_font, '', 9.5)
        pdf.write(6, crop_name_ur)
    pdf.set_font(en_font, '', 9.5)
    pdf.write(6, ')')
    pdf.ln(6)

    # Disease row -- bold + a brighter red (green when healthy) for BOTH
    # languages, with the Urdu portion rendered in UrduFont so it's visible.
    pdf.set_text_color(30, 30, 30)
    pdf.set_x(text_x)
    pdf.set_font(en_font, 'B', 9.5)
    pdf.write(6, 'Disease: ')
    if result.get('has_disease'):
        pdf.set_text_color(200, 0, 0)
    else:
        pdf.set_text_color(27, 94, 32)
    pdf.set_font(en_font, 'B', 9.5)
    pdf.write(6, f'{disease_en} / ')
    if has_urdu_font:
        pdf.set_font('UrduFont', '', 11)
        pdf.write(6, format_urdu_pdf_text(disease_ur))
    else:
        pdf.set_font(en_font, 'B', 9.5)
        pdf.write(6, disease_ur)
    pdf.ln(6)

    # Status row -- same mixed-font fix as Crop Name.
    pdf.set_text_color(30, 30, 30)
    pdf.set_x(text_x)
    pdf.set_font(en_font, 'B', 9.5)
    pdf.write(6, 'Status: ')
    if result.get('has_disease'):
        status_en, status_ur = 'Infected', 'متاثرہ'
    elif not result.get('image_matches_selected_crop'):
        status_en, status_ur = 'Mismatch', 'غیر متعلقہ'
    else:
        status_en, status_ur = 'Healthy', 'صحت مند'
    pdf.set_font(en_font, '', 9.5)
    pdf.write(6, f'{status_en} / ')
    if has_urdu_font:
        pdf.set_font('UrduFont', '', 10.5)
        pdf.write(6, format_urdu_pdf_text(status_ur))
    else:
        pdf.set_font(en_font, '', 9.5)
        pdf.write(6, status_ur)
    pdf.ln(6)
    # Source Doc row removed per request.

    pdf.set_xy(14, max(pdf.get_y(), start_y + 63))

    pdf.set_draw_color(210, 220, 212)
    pdf.set_line_width(0.2)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(5)

    pdf.set_text_color(30, 80, 40)
    pdf.set_font(en_font, 'B', 11)
    pdf.cell(0, 6, 'ENGLISH DIAGNOSTIC DETAILS', ln=True)
    pdf.set_draw_color(30, 80, 40)
    pdf.set_line_width(0.3)
    pdf.line(14, pdf.get_y(), 85, pdf.get_y())
    pdf.ln(4)

    def en_subheading(label):
        pdf.set_text_color(40, 40, 40)
        pdf.set_font(en_font, 'B', 9.5)
        pdf.cell(0, 5, label, ln=True)
        underline_w = pdf.get_string_width(label) + 1
        pdf.set_draw_color(150, 165, 152)
        pdf.set_line_width(0.2)
        pdf.line(14, pdf.get_y(), 14 + underline_w, pdf.get_y())
        pdf.ln(2)

    en_subheading('Symptoms:')
    pdf.set_font(en_font, '', 9)
    pdf.multi_cell(182, 5, result.get('symptoms_en', 'N/A'))
    pdf.ln(3)

    en_subheading('Diagnosis:')
    pdf.set_font(en_font, '', 9)
    pdf.multi_cell(182, 5, result.get('diagnosis_en', 'N/A'))
    pdf.ln(3)

    en_subheading('Management:')
    pdf.set_font(en_font, '', 9)
    pdf.multi_cell(182, 5, result.get('management_en', 'N/A'))
    pdf.ln(5)

    pdf.set_draw_color(210, 220, 212)
    pdf.set_line_width(0.2)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(5)

    if has_urdu_font:
        pdf.set_text_color(30, 80, 40)
        pdf.set_font('UrduFont', '', 13)
        pdf.cell(
            0,
            7,
            format_urdu_pdf_text('اردو تشخیصی تفصیلات'),
            ln=True,
            align='R',
        )
        pdf.set_draw_color(30, 80, 40)
        pdf.set_line_width(0.3)
        pdf.line(125, pdf.get_y(), 196, pdf.get_y())
        pdf.ln(4)

        def ur_subheading(label):
            pdf.set_text_color(30, 80, 40)
            pdf.set_font('UrduFont', '', 11.5)
            txt = format_urdu_pdf_text(label)
            pdf.cell(0, 6, txt, ln=True, align='R')
            underline_w = pdf.get_string_width(txt) + 2
            pdf.set_draw_color(150, 165, 152)
            pdf.set_line_width(0.2)
            pdf.line(196 - underline_w, pdf.get_y(), 196, pdf.get_y())
            pdf.ln(2)
            pdf.set_text_color(40, 40, 40)
            pdf.set_font('UrduFont', '', 10.5)

        ur_subheading('علامات:')
        symptoms_ur_reshaped = format_urdu_pdf_text(
            result.get('symptoms_ur', 'N/A')
        )
        pdf.multi_cell(182, 7, symptoms_ur_reshaped, align='R')
        pdf.ln(3)

        ur_subheading('تشخیص:')
        diagnosis_ur_reshaped = format_urdu_pdf_text(
            result.get('diagnosis_ur', 'N/A')
        )
        pdf.multi_cell(182, 7, diagnosis_ur_reshaped, align='R')
        pdf.ln(3)

        ur_subheading('انتظام و علاج:')
        management_ur_reshaped = format_urdu_pdf_text(
            result.get('management_ur', 'N/A')
        )
        pdf.multi_cell(182, 7, management_ur_reshaped, align='R')

    clean_crop = re.sub(r'[^a-zA-Z0-9]', '_', crop_name).strip('_')
    clean_disease = re.sub(r'[^a-zA-Z0-9]', '_', disease_en).strip('_')
    unique_id = uuid.uuid4().hex[:8]
    pdf_filename = f'{clean_crop}_{clean_disease}_{unique_id}_Report.pdf'
    out_path = os.path.join(REPORTS_DIR, pdf_filename)

    pdf.output(out_path)
    return out_path