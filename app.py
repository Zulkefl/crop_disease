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
import google.generativeai as genai
from PIL import Image
import streamlit as st

# ---------------------------------------------------------------------------
# Global Configurations & Repository Font Paths
# ---------------------------------------------------------------------------
PKT = ZoneInfo("Asia/Karachi")
REPORTS_DIR = "generated_reports"
AUDIO_DIR = "generated_audio"
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)

# File paths matching your Hugging Face Space repository
URDU_FONT_PATH = "fonts/NotoNastaliqUrdu-Regular.ttf"
BASKERVILLE_REGULAR_PATH = "fonts/LibreBaskerville-Regular.ttf"
BASKERVILLE_BOLD_PATH = "fonts/LibreBaskerville-Bold.ttf"

# Configure Gemini API
GENAI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if GENAI_API_KEY:
    genai.configure(api_key=GENAI_API_KEY)

# ---------------------------------------------------------------------------
# Pathological Diagnostic System Prompt
# ---------------------------------------------------------------------------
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
# Helper Functions
# ---------------------------------------------------------------------------
def prepare_urdu_text_for_pdf(text: str) -> str:
    """Cleans, reshapes, and formats Urdu text for correct RTL display in FPDF2."""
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
# Custom PDF Canvas Layout
# ---------------------------------------------------------------------------
class CropReportPDF(FPDF):

    def header(self):
        # Double Page Frame Border (Safe from clipping)
        self.set_draw_color(32, 56, 80)  # #203850 Dark Blue
        self.set_line_width(0.8)
        self.rect(8, 8, 194, 281)

        self.set_draw_color(228, 225, 208)  # #E4E1D0 Ivory Accent Line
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

    # Font Setup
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

    # 1. Header Banner
    pdf.set_fill_color(32, 56, 80)
    pdf.rect(12, 12, 186, 22, "F")

    pdf.set_xy(12, 15)
    pdf.set_text_color(228, 225, 208)
    pdf.set_font(en_font, "B", 14)
    pdf.cell(186, 6, "CROP HEALTH DIAGNOSTIC REPORT", ln=True, align="C")

    pdf.set_font(en_font, "", 8.5)
    pdf.set_text_color(180, 195, 210)
    pdf.cell(186, 5, f"Generated On: {gen_time}", ln=True, align="C")

    # 2. Image & Metadata Grid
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

    # Metadata Column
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

    # Offset below image
    pdf.set_xy(14, max(start_y + 60, pdf.get_y() + 6))

    pdf.set_draw_color(210, 215, 220)
    pdf.set_line_width(0.2)
    pdf.line(14, pdf.get_y(), 194, pdf.get_y())
    pdf.ln(4)

    # 3. English Diagnostic Details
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

    # 4. Urdu Diagnostic Details (Using Noto Nastaliq Urdu with 10mm line spacing)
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

        # Urdu Symptoms
        pdf.set_font("UrduFont", "", 11)
        sym_lbl = prepare_urdu_text_for_pdf("علامات:")
        pdf.cell(0, 7, sym_lbl, ln=True, align="R")

        pdf.set_font("UrduFont", "", 10)
        symptoms_ur = prepare_urdu_text_for_pdf(
            result.get("symptoms_ur", "معلومات دستیاب نہیں")
        )
        pdf.multi_cell(180, 10, symptoms_ur, align="R")
        pdf.ln(3)

        # Urdu Diagnosis
        pdf.set_font("UrduFont", "", 11)
        diag_lbl = prepare_urdu_text_for_pdf("تشخیص اور علاج:")
        pdf.cell(0, 7, diag_lbl, ln=True, align="R")

        pdf.set_font("UrduFont", "", 10)
        diagnosis_ur = prepare_urdu_text_for_pdf(
            result.get("diagnosis_ur", "معلومات دستیاب نہیں")
        )
        pdf.multi_cell(180, 10, diagnosis_ur, align="R")

    # Export filename pattern: <Crop>_<Disease>_Report.pdf
    safe_crop = re.sub(r"[^a-zA-Z0-9]", "_", crop_en).strip("_")
    safe_disease = re.sub(r"[^a-zA-Z0-9]", "_", disease_en).strip("_")
    pdf_filename = f"{safe_crop}_{safe_disease}_Report.pdf"
    output_path = os.path.join(REPORTS_DIR, pdf_filename)

    pdf.output(output_path)
    return output_path


# ---------------------------------------------------------------------------
# Gemini Vision Pipeline
# ---------------------------------------------------------------------------
def analyze_crop_image(image: Image.Image, selected_crop: str) -> dict:
    if not GENAI_API_KEY:
        return {"error": "GEMINI_API_KEY environment variable is missing."}

    model = genai.GenerativeModel(
        model_name="gemini-1.5-flash",
        generation_config={"response_mime_type": "application/json"},
    )

    prompt = SYSTEM_PROMPT.replace("<<CROP_NAME>>", selected_crop)

    try:
        response = model.generate_content([prompt, image])
        result = json.loads(response.text)
        return result
    except Exception as e:
        return {"error": f"Failed to analyze image: {str(e)}"}


# ---------------------------------------------------------------------------
# Streamlit Interface
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Crop Health Diagnostic System", page_icon="🌾", layout="wide"
    )

    st.markdown(
        """
        <style>
        .stApp {
            background-color: #121e28;
            color: #E4E1D0;
        }
        .main-header {
            color: #E4E1D0;
            font-size: 24px;
            font-weight: bold;
            border-bottom: 2px solid #203850;
            padding-bottom: 8px;
            margin-bottom: 20px;
        }
        div.stButton > button {
            background-color: #203850;
            color: #E4E1D0;
            border-radius: 0px;
            border: 1px solid #E4E1D0;
            font-weight: bold;
        }
        div.stButton > button:hover {
            background-color: #E4E1D0;
            color: #203850;
        }
        </style>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='main-header'>AI CROP DISEASE IDENTIFICATION & DIAGNOSTIC SYSTEM</div>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.subheader("Step 1: Input Parameters")
        selected_crop = st.selectbox(
            "Select Crop Type / فصل منتخب کریں",
            [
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
        )

        uploaded_file = st.file_uploader(
            "Upload Crop Leaf Image / تصویر اپ لوڈ کریں",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(
                image, caption="Uploaded Image Preview", use_container_width=True
            )

            if st.button("Analyze Crop Health", type="primary"):
                with st.spinner("Analyzing diagnostic features..."):
                    result = analyze_crop_image(image, selected_crop)

                    if "error" in result:
                        st.error(result["error"])
                    else:
                        st.session_state["analysis_result"] = result
                        st.session_state["uploaded_image"] = image
                        st.session_state["selected_crop"] = selected_crop

    with col2:
        st.subheader("Step 2: Diagnostic Results")

        if "analysis_result" in st.session_state:
            res = st.session_state["analysis_result"]
            img = st.session_state["uploaded_image"]
            crop_name = st.session_state["selected_crop"]

            res_col_en, res_col_ur = st.columns(2)

            with res_col_en:
                st.markdown("### English Summary")
                st.write(f"**Crop:** {res.get('crop_name_en', crop_name)}")
                st.write(
                    f"**Disease:** {res.get('disease_name_en', 'Unknown')}"
                )
                st.write(f"**Symptoms:** {res.get('symptoms_en', '')}")
                st.write(
                    f"**Diagnosis & Remedy:** {res.get('diagnosis_en', '')}"
                )

                if st.button("🔊 Play English Audio"):
                    audio_path = os.path.join(AUDIO_DIR, "en_diagnosis.mp3")
                    text = f"Crop: {res.get('crop_name_en')}. Disease: {res.get('disease_name_en')}. Symptoms: {res.get('symptoms_en')}. Management: {res.get('diagnosis_en')}"
                    generate_audio_sync(text, "en-US-AvaNeural", audio_path)
                    st.audio(audio_path)

            with res_col_ur:
                st.markdown("### اردو خلاصہ")
                st.write(f"**فصل:** {res.get('crop_name_ur', '')}")
                st.write(f"**بیماری:** {res.get('disease_name_ur', '')}")
                st.write(f"**علامات:** {res.get('symptoms_ur', '')}")
                st.write(f"**تشخیص اور علاج:** {res.get('diagnosis_ur', '')}")

                if st.button("🔊 اردو آواز سنیں"):
                    audio_path = os.path.join(AUDIO_DIR, "ur_diagnosis.mp3")
                    text = f"فصل: {res.get('crop_name_ur')}. بیماری: {res.get('disease_name_ur')}. علامات: {res.get('symptoms_ur')}. علاج: {res.get('diagnosis_ur')}"
                    generate_audio_sync(text, "ur-PK-UzmaNeural", audio_path)
                    st.audio(audio_path)

            st.markdown("---")

            # PDF Generation & Download
            pdf_path = build_pdf_report(res, img, crop_name)

            if os.path.exists(pdf_path):
                with open(pdf_path, "rb") as pdf_file:
                    st.download_button(
                        label="📄 Download Professional PDF Report",
                        data=pdf_file,
                        file_name=os.path.basename(pdf_path),
                        mime="application/pdf",
                    )


if __name__ == "__main__":
    main()