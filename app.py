# ---------------------------------------------------------------------------
# PDF Report Generation
# ---------------------------------------------------------------------------
def format_urdu_pdf_text(text: str) -> str:
    """Reshapes and reorders Urdu text for correct RTL rendering in PDF."""
    if not text:
        return ""
    # Standardize spaces and reshape Arabic/Urdu ligatures
    cleaned = re.sub(r'\s+', ' ', text.strip())
    reshaped = arabic_reshaper.reshape(cleaned)
    return get_display(reshaped)


class ProfessionalPDFReport(FPDF):

    def header(self):
        # Outer Page Border Frame
        self.set_draw_color(46, 64, 50)  # Forest Green (#2e4032)
        self.set_line_width(0.8)
        self.rect(8, 8, 194, 281)

        self.set_draw_color(180, 200, 185)  # Light Accent Line
        self.set_line_width(0.3)
        self.rect(9.5, 9.5, 191, 278)

    def footer(self):
        self.set_y(-16)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(120, 120, 120)
        self.cell(
            0,
            8,
            f'Page {self.page_no()}  |  AI Crop Health Diagnostic System Report',
            align='C',
        )


def build_pdf_report(result, pil_image, crop_name, crop_name_ur):
    pdf = ProfessionalPDFReport(format='A4', unit='mm')
    pdf.set_margins(12, 12, 12)
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Font Configurations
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
            has_urdu_font = True
        except Exception as e:
            print(f'Urdu Font Load Error: {e}')

    # Metadata & Variables
    gen_time = datetime.now(PKT).strftime('%B %d, %Y - %I:%M %p PKT')
    disease_en = result.get(
        'disease_name_en',
        'Healthy' if not result.get('has_disease') else 'Unknown',
    )
    disease_ur = result.get(
        'disease_name_ur',
        'صحت مند' if not result.get('has_disease') else 'نامعلوم',
    )

    # -----------------------------------------------------------------------
    # 1. HEADER BANNER
    # -----------------------------------------------------------------------
    pdf.set_fill_color(27, 36, 30)  # Dark Forest Green (#1b241e)
    pdf.rect(11, 11, 188, 22, 'F')

    pdf.set_xy(11, 14)
    pdf.set_text_color(129, 199, 132)  # Light Green (#81c784)
    pdf.set_font(en_font, 'B', 14)
    pdf.cell(188, 6, 'CROP HEALTH DIAGNOSTIC REPORT', ln=True, align='C')

    pdf.set_font(en_font, '', 8.5)
    pdf.set_text_color(200, 215, 205)
    pdf.cell(188, 5, f'Generated On: {gen_time}', ln=True, align='C')
    pdf.ln(6)

    # -----------------------------------------------------------------------
    # 2. IMAGE & SUMMARY METADATA GRID
    # -----------------------------------------------------------------------
    start_y = pdf.get_y()

    # Image Card Container (Left Column)
    if pil_image:
        temp_img_path = os.path.join(
            REPORTS_DIR, f'temp_{uuid.uuid4().hex}.jpg'
        )
        pil_image.save(temp_img_path)

        img_x, img_y, img_w, img_h = 13, start_y, 55, 55

        # Border box around image
        pdf.set_fill_color(245, 247, 245)
        pdf.set_draw_color(46, 64, 50)
        pdf.set_line_width(0.4)
        pdf.rect(img_x - 1, img_y - 1, img_w + 2, img_h + 2, 'DF')

        pdf.image(temp_img_path, x=img_x, y=img_y, w=img_w, h=img_h)

        try:
            os.remove(temp_img_path)
        except Exception:
            pass
        meta_x = 73
    else:
        meta_x = 13

    # Metadata Details (Right Column)
    pdf.set_xy(meta_x, start_y)
    pdf.set_text_color(46, 77, 52)
    pdf.set_font(en_font, 'B', 11)
    pdf.cell(0, 6, 'SUMMARY METADATA', ln=True)

    pdf.set_draw_color(46, 77, 52)
    pdf.set_line_width(0.3)
    pdf.line(meta_x, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(3)

    # Rows formatting helper
    def add_meta_row(label, value_en, value_ur=''):
        pdf.set_x(meta_x)
        pdf.set_font(en_font, 'B', 9.5)
        pdf.set_text_color(50, 50, 50)
        pdf.cell(28, 6, label, ln=False)

        pdf.set_font(en_font, '', 9.5)
        pdf.set_text_color(20, 20, 20)
        text = f'{value_en}' + (f' ({value_ur})' if value_ur else '')
        pdf.cell(0, 6, text, ln=True)

    add_meta_row('Crop Name:', crop_name, crop_name_ur)
    add_meta_row('Disease:', disease_en, disease_ur)

    status_str = (
        'Infected'
        if result.get('has_disease')
        else (
            'Mismatch Detected'
            if not result.get('image_matches_selected_crop')
            else 'Healthy (No Infection)'
        )
    )
    add_meta_row('Status:', status_str)

    # Position Y below the metadata block
    pdf.set_xy(13, max(pdf.get_y() + 4, start_y + 59))

    pdf.set_draw_color(210, 220, 212)
    pdf.set_line_width(0.2)
    pdf.line(13, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(4)

    # -----------------------------------------------------------------------
    # 3. ENGLISH DIAGNOSTIC DETAILS
    # -----------------------------------------------------------------------
    pdf.set_text_color(30, 80, 40)
    pdf.set_font(en_font, 'B', 11)
    pdf.cell(0, 6, 'ENGLISH DIAGNOSTIC DETAILS', ln=True)

    pdf.set_draw_color(30, 80, 40)
    pdf.set_line_width(0.3)
    pdf.line(13, pdf.get_y(), 80, pdf.get_y())
    pdf.ln(3)

    # Symptoms
    pdf.set_font(en_font, 'B', 9.5)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(0, 5, 'Symptoms:', ln=True)

    pdf.set_font(en_font, '', 9)
    pdf.set_text_color(60, 60, 60)
    pdf.multi_cell(182, 4.8, result.get('symptoms_en', 'N/A'))
    pdf.ln(2)

    # Diagnosis & Management
    pdf.set_font(en_font, 'B', 9.5)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(0, 5, 'Diagnosis & Management:', ln=True)

    pdf.set_font(en_font, '', 9)
    pdf.set_text_color(60, 60, 60)
    pdf.multi_cell(182, 4.8, result.get('diagnosis_en', 'N/A'))
    pdf.ln(4)

    pdf.set_draw_color(210, 220, 212)
    pdf.set_line_width(0.2)
    pdf.line(13, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(4)

    # -----------------------------------------------------------------------
    # 4. URDU DIAGNOSTIC DETAILS (RTL FIX)
    # -----------------------------------------------------------------------
    if has_urdu_font:
        pdf.set_text_color(30, 80, 40)
        pdf.set_font('UrduFont', '', 12)

        header_ur = format_urdu_pdf_text('اردو تشخیصی تفصیلات')
        pdf.cell(0, 7, header_ur, ln=True, align='R')

        pdf.set_draw_color(30, 80, 40)
        pdf.set_line_width(0.3)
        pdf.line(125, pdf.get_y(), 195, pdf.get_y())
        pdf.ln(4)

        pdf.set_text_color(40, 40, 40)

        # Urdu Symptoms
        pdf.set_font('UrduFont', '', 11)
        sym_title = format_urdu_pdf_text('علامات:')
        pdf.cell(0, 6, sym_title, ln=True, align='R')

        pdf.set_font('UrduFont', '', 10)
        symptoms_ur = format_urdu_pdf_text(result.get('symptoms_ur', 'N/A'))
        # Using h=9 for proper Nastaliq line height without clipping
        pdf.multi_cell(182, 9, symptoms_ur, align='R')
        pdf.ln(3)

        # Urdu Diagnosis & Remedy
        pdf.set_font('UrduFont', '', 11)
        diag_title = format_urdu_pdf_text('تشخیص اور علاج:')
        pdf.cell(0, 6, diag_title, ln=True, align='R')

        pdf.set_font('UrduFont', '', 10)
        diagnosis_ur = format_urdu_pdf_text(result.get('diagnosis_ur', 'N/A'))
        pdf.multi_cell(182, 9, diagnosis_ur, align='R')

    # -----------------------------------------------------------------------
    # 5. DYNAMIC FILE NAMING (<Crop>_<Disease>_Report.pdf)
    # -----------------------------------------------------------------------
    clean_crop = re.sub(r'[^a-zA-Z0-9]', '_', crop_name).strip('_')
    clean_disease = re.sub(r'[^a-zA-Z0-9]', '_', disease_en).strip('_')
    pdf_filename = f'{clean_crop}_{clean_disease}_Report.pdf'
    out_path = os.path.join(REPORTS_DIR, pdf_filename)

    pdf.output(out_path)
    return out_path