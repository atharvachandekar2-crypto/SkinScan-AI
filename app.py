"""Streamlit web application for SkinScan AI."""

import html

import pandas as pd
from PIL import Image
import streamlit as st

from predict import (
    CLASS_INFO,
    CLASS_NAMES,
    MODEL_PATH,
    load_trained_model,
    model_exists,
    predict_image,
)

st.set_page_config(
    page_title="SkinScan AI | Dermoscopic Image Analysis",
    page_icon="🩺",
    layout="wide",
)

CONFIDENCE_THRESHOLD = 0.60


def inject_styles() -> None:
    """Apply clean, healthcare-inspired styling with navy and muted teal accents."""
    st.markdown(
        """
        <style>
        /* Layout & Typography */
        .stApp {
            background-color: #F7F9FB;
            color: #0F2942;
            font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
        }
        [data-testid="stDecoration"] {
            display: none;
        }
        .block-container {
            max-width: 980px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3, h4 {
            color: #0F2942;
            letter-spacing: -0.01em;
        }

        /* Brand Header */
        .skinscan-header {
            background-color: #FFFFFF;
            border: 1px solid #DCE4EC;
            border-top: 4px solid #0D7377;
            border-radius: 10px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(15, 41, 66, 0.05);
        }
        .skinscan-badge {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #0D7377;
            background-color: #EBF5F5;
            border: 1px solid #CCE5E5;
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            margin-bottom: 0.55rem;
        }
        .skinscan-title {
            font-size: 1.9rem;
            font-weight: 700;
            color: #0F2942;
            margin: 0 0 0.25rem 0;
            line-height: 1.2;
        }
        .skinscan-subtitle {
            font-size: 0.98rem;
            color: #475569;
            margin: 0;
            line-height: 1.5;
        }

        /* Medical Disclaimer */
        .disclaimer-box {
            background-color: #FFFDF7;
            border: 1px solid #EBD9B4;
            border-left: 4px solid #B45309;
            border-radius: 8px;
            padding: 0.9rem 1.15rem;
            margin-bottom: 1.5rem;
            color: #334155;
            font-size: 0.9rem;
            line-height: 1.55;
        }
        .disclaimer-box strong {
            color: #78350F;
        }

        /* Bordered Cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #DCE4EC;
            border-radius: 10px;
            box-shadow: 0 1px 3px rgba(15, 41, 66, 0.05);
        }

        /* Section Labels */
        .section-heading {
            font-size: 1.05rem;
            font-weight: 600;
            color: #0F2942;
            margin: 0 0 0.25rem 0;
        }
        .section-hint {
            font-size: 0.88rem;
            color: #64748B;
            margin: 0 0 0.85rem 0;
        }

        /* Primary Action Button */
        div.stButton > button[kind="primary"] {
            background-color: #0D7377;
            border: 1px solid #0D7377;
            color: #FFFFFF;
            font-weight: 600;
            border-radius: 8px;
            padding: 0.55rem 1.2rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #09585B;
            border-color: #09585B;
            color: #FFFFFF;
        }
        div.stButton > button[kind="primary"]:focus {
            box-shadow: 0 0 0 2px rgba(13, 115, 119, 0.25);
        }

        /* File Uploader */
        [data-testid="stFileUploaderDropzone"] {
            background-color: #F8FAFC;
            border: 1px dashed #CBD5E1;
            border-radius: 8px;
        }

        /* Prediction Summary */
        .result-code-pill {
            display: inline-block;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            color: #FFFFFF;
            background-color: #0F2942;
            border-radius: 6px;
            padding: 0.2rem 0.6rem;
            margin-right: 0.45rem;
            vertical-align: middle;
        }
        .group-pill {
            display: inline-block;
            font-size: 0.8rem;
            font-weight: 600;
            border-radius: 6px;
            padding: 0.2rem 0.6rem;
            vertical-align: middle;
        }
        .group-benign {
            background-color: #EBF5F5;
            color: #0D7377;
            border: 1px solid #CCE5E5;
        }
        .group-premalignant {
            background-color: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
        }
        .group-malignant {
            background-color: #FEE2E2;
            color: #991B1B;
            border: 1px solid #FECACA;
        }
        .result-name {
            font-size: 1.35rem;
            font-weight: 700;
            color: #0F2942;
            margin: 0.6rem 0 0.35rem 0;
            line-height: 1.3;
        }
        .confidence-row {
            font-size: 0.92rem;
            color: #475569;
            margin-bottom: 0.35rem;
        }
        .confidence-value {
            font-weight: 700;
            color: #0D7377;
            font-size: 1.05rem;
        }

        /* Educational Card */
        .edu-block {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.9rem 1rem;
            margin-top: 0.75rem;
            font-size: 0.92rem;
            line-height: 1.6;
            color: #334155;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_model():
    """Load and cache the trained MobileNetV2 model."""
    return load_trained_model(MODEL_PATH)


def render_header() -> None:
    """Render the SkinScan AI clinical header."""
    st.markdown(
        """
        <div class="skinscan-header">
            <div class="skinscan-badge">Dermatology AI · Educational Support</div>
            <h1 class="skinscan-title">SkinScan AI</h1>
            <p class="skinscan-subtitle">
                Dermoscopic skin lesion classification across seven HAM10000 diagnostic categories
                using MobileNetV2 transfer learning.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    """Display a clear medical disclaimer."""
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Medical Disclaimer:</strong> SkinScan AI is an academic AI/ML prototype developed
            strictly for educational purposes using the HAM10000 dermoscopic dataset. It is
            <strong>not</strong> a medical device, does not provide a clinical diagnosis, and must not
            replace examination by a qualified dermatologist or healthcare professional.
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_group_pill_class(group_text: str) -> str:
    """Map clinical group text to a subtle pill style."""
    lower = group_text.lower()
    if "pre-malignant" in lower:
        return "group-premalignant"
    if "malignant" in lower:
        return "group-malignant"
    return "group-benign"


def main() -> None:
    inject_styles()
    render_header()
    render_disclaimer()

    if not model_exists(MODEL_PATH):
        with st.container(border=True):
            st.error("Trained model not found.")
            st.info(
                f"Expected model file at: `{MODEL_PATH}`\n\n"
                "Please complete setup before running predictions:\n"
                "1. Download the **HAM10000** dataset (`HAM10000_metadata.csv` and image folders).\n"
                "2. Place the dataset files inside the `data/` folder.\n"
                "3. Train the model by running:\n"
                "```bash\n"
                "python train.py\n"
                "```\n"
                "4. Refresh this page once training finishes."
            )
        st.stop()

    with st.container(border=True):
        st.markdown(
            '<p class="section-heading">1. Upload Dermoscopic Image</p>'
            '<p class="section-hint">Select a clear dermoscopic skin lesion image in JPG, JPEG, or PNG format.</p>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload a dermoscopic skin lesion image",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG, PNG.",
            label_visibility="collapsed",
        )
        if uploaded_file is None:
            st.caption(
                "Supported HAM10000 categories: "
                + ", ".join(CLASS_NAMES)
                + "."
            )

    if uploaded_file is None:
        st.session_state.pop("analysis_file_key", None)
        st.session_state.pop("analysis_result", None)
        return

    file_key = (uploaded_file.name, uploaded_file.size)
    if st.session_state.get("analysis_file_key") != file_key:
        st.session_state["analysis_file_key"] = file_key
        st.session_state["analysis_result"] = None

    image = Image.open(uploaded_file)

    col_preview, col_result = st.columns([1, 1.3], gap="medium")

    with col_preview:
        with st.container(border=True):
            st.markdown(
                '<p class="section-heading">2. Image Preview</p>',
                unsafe_allow_html=True,
            )
            st.image(image, use_container_width=True)
            st.caption(f"{uploaded_file.name} · {image.width} × {image.height} px")
            analyse_clicked = st.button(
                "Analyse Image",
                type="primary",
                use_container_width=True,
            )

    if analyse_clicked:
        with st.spinner("Analysing dermoscopic image with MobileNetV2..."):
            model = get_model()
            st.session_state["analysis_result"] = predict_image(image, model=model)
            confidence = float(st.session_state["analysis_result"]["confidence"])
            if confidence < CONFIDENCE_THRESHOLD:
                print(f"[SkinScan AI] Rejected image: {confidence * 100:.2f}% confidence", flush=True)

    result = st.session_state.get("analysis_result")

    with col_result:
        with st.container(border=True):
            st.markdown(
                '<p class="section-heading">3. Classification Result</p>',
                unsafe_allow_html=True,
            )
            if result is None:
                st.info(
                    "Image loaded and ready. Click **Analyse Image** to compute "
                    "class probabilities across all seven HAM10000 categories."
                )
            elif float(result["confidence"]) < CONFIDENCE_THRESHOLD:
                st.warning(
                    "Inconclusive classification. The model has insufficient confidence "
                    "to provide a reliable result. Low confidence does not establish "
                    "whether the image is a valid dermoscopic image."
                )
                st.metric("Maximum model confidence", f"{float(result['confidence']) * 100:.2f}%")
                st.caption("Educational prototype only. Consult a qualified dermatologist for medical assessment.")
            else:
                pred_code = result["predicted_class"]
                confidence = result["confidence"]
                info = result["info"]
                pill_cls = get_group_pill_class(info["type"])

                st.markdown(
                    f'<div>'
                    f'<span class="result-code-pill">{html.escape(pred_code)}</span>'
                    f'<span class="group-pill {pill_cls}">{html.escape(info["type"])}</span>'
                    f'</div>'
                    f'<div class="result-name">{html.escape(info["name"])}</div>'
                    f'<div class="confidence-row">Model confidence: '
                    f'<span class="confidence-value">{confidence * 100:.2f}%</span></div>',
                    unsafe_allow_html=True,
                )
                st.progress(min(max(float(confidence), 0.0), 1.0))

                st.markdown(
                    f'<div class="edu-block">'
                    f'<strong>Educational Overview:</strong> {html.escape(info["description"])}<br><br>'
                    f'<strong>Typical Dermoscopic Features:</strong> {html.escape(info["common_features"])}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    if result is not None:
        with st.container(border=True):
            st.markdown(
                '<p class="section-heading">4. Seven-Class Probability Distribution</p>'
                '<p class="section-hint">Predicted probability across all seven HAM10000 categories.</p>',
                unsafe_allow_html=True,
            )
            if float(result["confidence"]) < CONFIDENCE_THRESHOLD:
                st.caption("Uncertain model scores only — not a diagnosis or evidence that the image is valid.")
            prob_rows = [
                {
                    "Code": code,
                    "Category": CLASS_INFO[code]["name"],
                    "Probability (%)": round(result["probabilities"][code] * 100, 2),
                }
                for code in CLASS_NAMES
            ]
            prob_df = pd.DataFrame(prob_rows).sort_values(
                by="Probability (%)", ascending=False
            )

            chart_col, table_col = st.columns([1.1, 1], gap="medium")
            with chart_col:
                st.bar_chart(
                    prob_df,
                    x="Code",
                    y="Probability (%)",
                    x_label="Probability (%)",
                    y_label="Category",
                    color="#0D7377",
                    horizontal=True,
                    sort=False,
                    height=290,
                )
            with table_col:
                st.dataframe(
                    prob_df.reset_index(drop=True),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Probability (%)": st.column_config.NumberColumn(
                            "Probability (%)",
                            format="%.2f%%",
                        )
                    },
                )


if __name__ == "__main__":
    main()
