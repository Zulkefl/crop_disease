import asyncio
import json
import os
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import arabic_reshaper
from bidi.algorithm import get_display
import edge_tts
from fpdf import FPDF
from google import genai
from google.genai import types
import gradio as gr
from PIL import Image

# ---------------------------------------------------------------------------
# Global Configurations & Repository Font Paths
# ---------------------------------------------------------------------------
PKT = ZoneInfo("Asia/Karachi")
REPORTS_DIR = "generated_reports"
AUDIO_DIR = "generated_audio"
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)

# Exact font filenames in your repo fonts/ directory
URDU_FONT_PATH = "fonts/NotoNastaliqUrdu-Regular.ttf"
BASKERVILLE_REGULAR_PATH = "fonts/LibreBaskerville-Regular.ttf"
BASKERVILLE_BOLD_PATH = "fonts/LibreBaskerville-Bold.ttf"

GENAI_API_KEY = os.getenv("GEMINI_API_KEY", "")

SYSTEM_PROMPT = """You are an expert plant pathologist analyzing agricultural crop photos.

Analyze the image provided and respond ONLY with a valid, raw JSON object matching this exact schema:
{
    "image_matches_selected_crop": true,
    "has_disease": true,
    "crop_name_en": "Rice",
    "crop_name_ur": "چاول",
    "disease_name_en": "Sheath Rot",
    "disease_name_ur": "دھان کا غلاف سڑن",
    "symptoms_en": "Detailed symptoms description in English...",
    "symptoms_ur": "علامات کی مکمل تفصیل اردو میں...",
    "diagnosis_en": "Detailed diagnosis, root cause, and chemical/biological remedies in English...",
    "diagnosis_ur": "تشخیص، وجوہات اور مکمل علاج اردو میں..."
}

CRITICAL RULES FOR URDU TERMINOLOGY:
- NEVER use English transliterations in Urdu text (e.g., DO NOT write "لیف اسکیالڈ", "بلاسٹ", "کینکر", or "شیتھ روٹ").
- ALWAYS use native agricultural Urdu terminology used by local farmers and agricultural extensions:
  * Sheath Rot -> دھان کا غلاف سڑن
  * Leaf Scald -> چاول کے پتے کا جھلساؤ
  * Rice Blast -> دھان کا جھلساؤ
  * Brown Spot -> بھورے دھبے
  * Rust -> رتاوا
  * Powdery Mildew -> سفید فپھوندی
- Write symptoms and remedies in fluent, natural agricultural Urdu using local farming vocabulary.
- Ensure all JSON strings are cleanly escaped and properly formatted.
"""


# ---------------------------------------------------------------------------
# Text & Audio Processing
# ---------------------------------------------------------------------------
def prepare_urdu_text_for_pdf(text: str) -> str:
    """Cleans, reshapes, and applies RTL layout ordering for Urdu text in FPDF2."""
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    try:
        reshaped = arabic_reshaper.reshape(cleaned)
        return get_display(reshaped)
    except Exception as e:
        print(f"Urdu reshaping error: {e}")
        return cleaned


def generate_audio_sync(text: str, voice: str, output_path: str):
    """Generates TTS audio file synchronously using Edge-TTS."""

    async def _gen():
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output_path)

    asyncio.run(_gen())


# ---------------------------------------------------------------------------
# FPDF Canvas Layout Engine
# ---------------------------------------------------------------------------
class CropReportPDF(FPDF):

    def header(self):
        self.set_draw_color(32, 56, 80)
        self.set_line_width(0.8)
        self.rect(8, 8, 194, 281)

        self.set_draw_color(228, 225, 208)
        self.set_line_width(0.3)
        self.rect(9.5, 9.5, 191, 278)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 100, 100)
        self.cell(
            0,
            8,
            f"Page {self.page_no()} | AI Crop Health Diagnostic System Report",
            align="C",
        )


def build_pdf_report(result: dict, pil_image: Image.Image, crop_select_en: str) -> str:
    pdf = CropReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(12, 12, 12)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    en_font = "Helvetica"
    if os.path.isfile(BASKERVILLE_REGULAR_PATH):
        try:
            pdf.add_font("Baskerville", "", BASKERVILLE_REGULAR_PATH)
            pdf.add_font(
                "Baskerville",
                "B",
                BASKERVILLE_BOLD_PATH
                if os.path.isfile(BASKERVILLE_BOLD_PATH)
                else BASKERVILLE_REGULAR_PATH,
            )
            en_font = "Baskerville"
        except Exception as e:
            print(f"Baskerville font load error: {e}")

    has_urdu_font = False
    if os.path.isfile(URDU_FONT_PATH):
        try:
            pdf.add_font("UrduFont", "", URDU_FONT_PATH)
            has_urdu_font = True
        except Exception as e:
            print(f"Urdu font load error: {e}")

    gen_time = datetime.now(PKT).strftime("%B %d, %Y - %I:%M %p PKT")

    crop_en = result.get("crop_name_en", crop_select_en)
    crop_ur = result.get("crop_name_ur", "")
    disease_en = result.get(
        "disease_name_en",
        "Healthy" if not result.get("has_disease") else "Unknown",
    )
    disease_ur = result.get(
        "disease_name_ur",
        "صحت مند" if not result.get("has_disease") else "نامعلوم",
    )

    # Top Header Banner
    pdf.set_fill_color(32, 56, 80)
    pdf.rect(12, 12, 186, 22, "F")

    pdf.set_xy(12, 15)
    pdf.set_text_color(228, 225, 208)
    pdf.set_font(en_font, "B", 14)
    pdf.cell(186, 6, "CROP HEALTH DIAGNOSTIC REPORT", ln=True, align="C")

    pdf.set_font(en_font, "", 8.5)
    pdf.set_text_color(180, 195, 210)
    pdf.cell(186, 5, f"Generated On: {gen_time}", ln=True, align="C")

    start_y = 40

    if pil_image:
        temp_img_path = os.path.join(REPORTS_DIR, "temp_input.jpg")
        pil_image.convert("RGB").save(temp_img_path, "JPEG")

        img_x, img_y, img_w, img_h = 14, start_y, 55, 55

        pdf.set_fill_color(245, 245, 242)
        pdf.set_draw_color(32, 56, 80)
        pdf.set_line_width(0.4)
        pdf.rect(img_x - 1, img_y - 1, img_w + 2, img_h + 2, "DF")

        pdf.image(temp_img_path, x=img_x, y=img_y, w=img_w, h=img_h)

        if os.path.exists(temp_img_path):
            os.remove(temp_img_path)

        meta_x = 74
    else:
        meta_x = 14

    pdf.set_xy(meta_x, start_y)
    pdf.set_text_color(32, 56, 80)
    pdf.set_font(en_font, "B", 11)
    pdf.cell(0, 6, "SUMMARY METADATA", ln=True)

    pdf.set_draw_color(32, 56, 80)
    pdf.set_line_width(0.3)
    pdf.line(meta_x, pdf.get_y(), 194, pdf.get_y())
    pdf.ln(4)

    def print_meta_row(label: str, val_en: str, val_ur: str = ""):
        pdf.set_x(meta_x)
        pdf.set_font(en_font, "B", 9.5)
        pdf.set_text_color(60, 60, 60)
        pdf.cell(26, 6, label, ln=False)

        pdf.set_font(en_font, "", 9.5)
        pdf.set_text_color(20, 20, 20)
        display_val = val_en + (f" ({val_ur})" if val_ur else "")
        pdf.cell(0, 6, display_val, ln=True)

    print_meta_row("Crop Name:", crop_en, crop_ur)
    print_meta_row("Disease:", disease_en, disease_ur)

    status_text = (
        "Infected"
        if result.get("has_disease")
        else (
            "Mismatch Detected"
            if not result.get("image_matches_selected_crop")
            else "Healthy"
        )
    )
    print_meta_row("Status:", status_text)

    pdf.set_xy(14, max(start_y + 60, pdf.get_y() + 6))

    pdf.set_draw_color(210, 215, 220)
    pdf.set_line_width(0.2)
    pdf.line(14, pdf.get_y(), 194, pdf.get_y())
    pdf.ln(4)

    # English Section
    pdf.set_text_color(32, 56, 80)
    pdf.set_font(en_font, "B", 11)
    pdf.cell(0, 6, "ENGLISH DIAGNOSTIC DETAILS", ln=True)

    pdf.set_draw_color(32, 56, 80)
    pdf.set_line_width(0.3)
    pdf.line(14, pdf.get_y(), 80, pdf.get_y())
    pdf.ln(3)

    pdf.set_font(en_font, "B", 9.5)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(0, 5, "Symptoms:", ln=True)

    pdf.set_font(en_font, "", 9)
    pdf.set_text_color(60, 60, 60)
    pdf.multi_cell(180, 5, result.get("symptoms_en", "N/A"))
    pdf.ln(2)

    pdf.set_font(en_font, "B", 9.5)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(0, 5, "Diagnosis & Management:", ln=True)

    pdf.set_font(en_font, "", 9)
    pdf.set_text_color(60, 60, 60)
    pdf.multi_cell(180, 5, result.get("diagnosis_en", "N/A"))
    pdf.ln(4)

    # Urdu Section
    if has_urdu_font:
        pdf.set_draw_color(210, 215, 220)
        pdf.set_line_width(0.2)
        pdf.line(14, pdf.get_y(), 194, pdf.get_y())
        pdf.ln(4)

        pdf.set_text_color(32, 56, 80)
        pdf.set_font("UrduFont", "", 12)

        header_ur = prepare_urdu_text_for_pdf("اردو تشخیصی تفصیلات")
        pdf.cell(0, 8, header_ur, ln=True, align="R")

        pdf.set_draw_color(32, 56, 80)
        pdf.set_line_width(0.3)
        pdf.line(124, pdf.get_y(), 194, pdf.get_y())
        pdf.ln(4)

        pdf.set_text_color(40, 40, 40)

        pdf.set_font("UrduFont", "", 11)
        sym_lbl = prepare_urdu_text_for_pdf("علامات:")
        pdf.cell(0, 7, sym_lbl, ln=True, align="R")

        pdf.set_font("UrduFont", "", 10)
        symptoms_ur = prepare_urdu_text_for_pdf(
            result.get("symptoms_ur", "معلومات دستیاب نہیں")
        )
        pdf.multi_cell(180, 10, symptoms_ur, align="R")
        pdf.ln(3)

        pdf.set_font("UrduFont", "", 11)
        diag_lbl = prepare_urdu_text_for_pdf("تشخیص اور علاج:")
        pdf.cell(0, 7, diag_lbl, ln=True, align="R")

        pdf.set_font("UrduFont", "", 10)
        diagnosis_ur = prepare_urdu_text_for_pdf(
            result.get("diagnosis_ur", "معلومات دستیاب نہیں")
        )
        pdf.multi_cell(180, 10, diagnosis_ur, align="R")

    safe_crop = re.sub(r"[^a-zA-Z0-9]", "_", crop_en).strip("_")
    safe_disease = re.sub(r"[^a-zA-Z0-9]", "_", disease_en).strip("_")
    pdf_filename = f"{safe_crop}_{safe_disease}_Report.pdf"
    output_path = os.path.join(REPORTS_DIR, pdf_filename)

    pdf.output(output_path)
    return output_path


# ---------------------------------------------------------------------------
# Gemini Pipeline
# ---------------------------------------------------------------------------
def analyze_crop_image(image: Image.Image, selected_crop: str) -> dict:
    if not GENAI_API_KEY:
        return {"error": "GEMINI_API_KEY environment variable is missing."}

    try:
        client = genai.Client(api_key=GENAI_API_KEY)
        prompt = SYSTEM_PROMPT.replace("<<CROP_NAME>>", selected_crop)

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt, image],
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
        )
        return json.loads(response.text)
    except Exception as e:
        return {"error": f"Failed to analyze image: {str(e)}"}


# ---------------------------------------------------------------------------
# Gradio Pipeline Handler
# ---------------------------------------------------------------------------
def process_diagnosis(image, selected_crop):
    if image is None:
        return (
            "### Error\nPlease upload a leaf image.",
            "",
            None,
            None,
            None,
        )

    result = analyze_crop_image(image, selected_crop)
    if "error" in result:
        return f"### Error\n{result['error']}", "", None, None, None

    crop_en = result.get("crop_name_en", selected_crop)
    disease_en = result.get(
        "disease_name_en",
        "Healthy" if not result.get("has_disease") else "Unknown",
    )
    symptoms_en = result.get("symptoms_en", "N/A")
    diagnosis_en = result.get("diagnosis_en", "N/A")

    crop_ur = result.get("crop_name_ur", "")
    disease_ur = result.get("disease_name_ur", "")
    symptoms_ur = result.get("symptoms_ur", "")
    diagnosis_ur = result.get("diagnosis_ur", "")

    en_summary = f"### English Diagnostic Summary\n- **Crop:** {crop_en}\n- **Disease:** {disease_en}\n\n**Symptoms:**\n{symptoms_en}\n\n**Diagnosis & Remedy:**\n{diagnosis_en}"
    ur_summary = f"### خلاصہ تشخیص (اردو)\n- **فصل:** {crop_ur}\n- **بیماری:** {disease_ur}\n\n**علامات:**\n{symptoms_ur}\n\n**تشخیص اور علاج:**\n{diagnosis_ur}"

    en_audio_path = os.path.join(AUDIO_DIR, "en_diagnosis.mp3")
    ur_audio_path = os.path.join(AUDIO_DIR, "ur_diagnosis.mp3")

    en_text = f"Crop: {crop_en}. Disease: {disease_en}. Symptoms: {symptoms_en}. Management: {diagnosis_en}"
    ur_text = f"فصل: {crop_ur}. بیماری: {disease_ur}. علامات: {symptoms_ur}. علاج: {diagnosis_ur}"

    try:
        generate_audio_sync(en_text, "en-US-AvaNeural", en_audio_path)
    except Exception:
        en_audio_path = None

    try:
        generate_audio_sync(ur_text, "ur-PK-UzmaNeural", ur_audio_path)
    except Exception:
        ur_audio_path = None

    pdf_path = build_pdf_report(result, image, selected_crop)

    return en_summary, ur_summary, en_audio_path, ur_audio_path, pdf_path


# ---------------------------------------------------------------------------
# Gradio Interface
# ---------------------------------------------------------------------------
with gr.Blocks(title="Crop Health Diagnostic System") as demo:
    gr.Markdown("# 🌾 AI CROP DISEASE IDENTIFICATION & DIAGNOSTIC SYSTEM")

    with gr.Row():
        with gr.Column():
            crop_input = gr.Dropdown(
                choices=[
                    "Rice",
                    "Wheat",
                    "Cotton",
                    "Sugarcane",
                    "Maize",
                    "Safflower",
                    "Sunflower",
                    "Turmeric",
                    "Chili",
                    "Sesamum",
                    "Jowar",
                    "Bajra",
                ],
                value="Rice",
                label="Select Crop Type / فصل منتخب کریں",
            )
            image_input = gr.Image(
                type="pil", label="Upload Crop Leaf Image / تصویر اپ لوڈ کریں"
            )
            analyze_btn = gr.Button("Analyze Crop Health", variant="primary")

        with gr.Column():
            with gr.Row():
                en_output = gr.Markdown(label="English Summary")
                ur_output = gr.Markdown(label="اردو خلاصہ")

            with gr.Row():
                en_audio = gr.Audio(
                    label="English Voice Diagnostics", type="filepath"
                )
                ur_audio = gr.Audio(
                    label="Urdu Voice Diagnostics / اردو آواز", type="filepath"
                )

            pdf_output = gr.File(label="Download Professional PDF Report")

    analyze_btn.click(
        fn=process_diagnosis,
        inputs=[image_input, crop_input],
        outputs=[en_output, ur_output, en_audio, ur_audio, pdf_output],
    )

if __name__ == "__main__":
    demo.launch()