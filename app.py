
import hashlib
import json

import streamlit as st

from src.config import (
    ASSETS_DIR,
    METADATA_PATH,
    DETECTION_CONFIDENCE,
    SUPPORTED_FORMATS,
    MAX_UPLOAD_SIZE_MB
)

from src.pipeline import PlateVisionPipeline

from src.utils import (
    decode_image,
    to_rgb,
    encode_image,
    export_csv,
    export_json
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="PlateVision AI",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# CUSTOM STYLES
# ==================================================

css_path = ASSETS_DIR / "styles.css"

if css_path.exists():

    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


# ==================================================
# CACHED AI ENGINE
# ==================================================

@st.cache_resource(show_spinner=False)
def load_pipeline():

    return PlateVisionPipeline()


@st.cache_data
def load_metadata():

    if not METADATA_PATH.exists():
        return {}

    try:

        with open(
            METADATA_PATH,
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except (OSError, json.JSONDecodeError):

        return {}


metadata = load_metadata()


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def clear_results():

    st.session_state.analysis_result = None
    st.session_state.analysis_key = None


def format_metric(value, format_spec):

    if value is None:
        return "Not available"

    return format(value, format_spec)


# ==================================================
# SESSION STATE
# ==================================================

if "analysis_result" not in st.session_state:

    st.session_state.analysis_result = None

if "analysis_key" not in st.session_state:

    st.session_state.analysis_key = None


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("PlateVision AI")

    st.caption("Analysis settings")

    confidence = st.slider(
        "Detection confidence",
        min_value=0.10,
        max_value=0.90,
        value=float(DETECTION_CONFIDENCE),
        step=0.05,
        help=(
            "Higher values may reduce false detections "
            "but can miss actual plates."
        )
    )

    ocr_mode = st.selectbox(
        "OCR processing mode",
        options=[
            "Fast",
            "Balanced",
            "Thorough"
        ],
        index=1
    )

    mode_descriptions = {
        "Fast": (
            "One preprocessing variant. "
            "Suitable for clear license plates."
        ),
        "Balanced": (
            "Two initial variants with "
            "low-confidence fallback."
        ),
        "Thorough": (
            "Six preprocessing variants. "
            "May require additional processing time."
        )
    }

    st.caption(mode_descriptions[ocr_mode])

    st.divider()

    st.subheader("AI components")

    st.markdown("""
    - **Detector:** YOLO11 Nano
    - **OCR:** EasyOCR
    - **Processing:** OpenCV
    - **Device:** CPU
    """)

    st.divider()

    st.button(
        "Clear results",
        width="stretch",
        on_click=clear_results
    )

    st.caption(
        "Images are processed in memory. "
        "The application does not intentionally "
        "save uploaded images to disk."
    )


# ==================================================
# APPLICATION HEADER
# ==================================================

st.markdown(
    """
    <div class="app-header">
        <h1>PlateVision AI</h1>
        <p>
            Intelligent License Plate Detection
            and Recognition System
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# MAIN TABS
# ==================================================

analysis_tab, performance_tab, about_tab = st.tabs([
    "Image Analysis",
    "Model Performance",
    "About Project"
])


# ==================================================
# IMAGE ANALYSIS
# ==================================================

with analysis_tab:

    st.subheader("Analyze a vehicle image")

    st.caption(
        "Upload an image to detect license plates "
        "and extract registration numbers."
    )

    uploaded_file = st.file_uploader(
        "Upload vehicle image",
        type=SUPPORTED_FORMATS,
        accept_multiple_files=False,
        help=(
            f"Maximum file size: "
            f"{MAX_UPLOAD_SIZE_MB} MB"
        )
    )

    if uploaded_file is None:

        clear_results()

        st.info(
            "Upload a vehicle image to begin analysis."
        )

    else:

        try:

            content = uploaded_file.getvalue()

            image = decode_image(content)

        except ValueError as error:

            clear_results()

            st.error(str(error))

        else:

            image_hash = hashlib.sha256(
                content
            ).hexdigest()

            current_key = (
                image_hash,
                confidence,
                ocr_mode
            )

            if st.session_state.analysis_key != current_key:

                clear_results()

            # --------------------------------------
            # COLLAPSIBLE IMAGE PREVIEW
            # --------------------------------------

            with st.expander(
                "Preview uploaded image",
                expanded=False
            ):

                st.image(
                    to_rgb(image),
                    caption="Input vehicle image",
                    width=400
                )

            st.caption(
                f"Processing resolution: "
                f"{image.shape[1]} × {image.shape[0]}"
            )

            # --------------------------------------
            # ANALYSIS BUTTON
            # --------------------------------------

            analyze = st.button(
                "Analyze Image",
                type="primary",
                width="stretch"
            )

            if analyze:

                clear_results()

                try:

                    with st.spinner(
                        "Loading AI models and "
                        "analyzing image..."
                    ):

                        pipeline = load_pipeline()

                        result = pipeline.process(
                            image,
                            confidence=confidence,
                            mode=ocr_mode.lower()
                        )

                    st.session_state.analysis_result = result
                    st.session_state.analysis_key = current_key

                except Exception as error:

                    clear_results()

                    st.error(
                        f"Analysis failed: {error}"
                    )

            result = st.session_state.analysis_result

            # --------------------------------------
            # ANALYSIS RESULTS
            # --------------------------------------

            if result is not None:

                st.divider()

                st.subheader("Analysis overview")

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Detected plates",
                    result["total_plates"]
                )

                c2.metric(
                    "Text extracted",
                    result["recognized_plates"]
                )

                c3.metric(
                    "Needs review",
                    result["needs_review"]
                )

                c4.metric(
                    "Processing time",
                    f"{result['total_time_ms'] / 1000:.2f}s"
                )

                st.caption(
                    f"Detection threshold: "
                    f"{confidence:.2f} | "
                    f"OCR mode: {ocr_mode}"
                )

                # ----------------------------------
                # IMAGE COMPARISON
                # ----------------------------------

                st.subheader("Detection results")

                left, right = st.columns(2)

                with left:

                    st.image(
                        to_rgb(image),
                        caption="Original image",
                        width="stretch"
                    )

                with right:

                    st.image(
                        to_rgb(result["annotated_image"]),
                        caption="Annotated image",
                        width="stretch"
                    )

                # ----------------------------------
                # NO DETECTION
                # ----------------------------------

                if not result["plates"]:

                    st.warning(
                        "No license plates detected. "
                        "Try a clearer image or a lower "
                        "detection confidence threshold."
                    )

                # ----------------------------------
                # INDIVIDUAL PLATE RESULTS
                # ----------------------------------

                else:

                    st.subheader(
                        "License plate recognition results"
                    )

                    for plate in result["plates"]:

                        with st.container(border=True):

                            st.markdown(
                                f"### Plate {plate['plate_id']}"
                            )

                            crop_col, details_col = st.columns(
                                [1, 2]
                            )

                            # ----------------------
                            # CROPPED PLATE
                            # ----------------------

                            with crop_col:

                                st.image(
                                    to_rgb(plate["crop"]),
                                    caption="Cropped license plate",
                                    width="stretch"
                                )

                                st.download_button(
                                    "Download crop",
                                    data=encode_image(
                                        plate["crop"]
                                    ),
                                    file_name=(
                                        f"plate_{plate['plate_id']}.png"
                                    ),
                                    mime="image/png",
                                    key=(
                                        f"crop_{plate['plate_id']}"
                                    ),
                                    width="stretch"
                                )

                            # ----------------------
                            # OCR DETAILS
                            # ----------------------

                            with details_col:

                                text = (
                                    plate["plate_number"]
                                    or "Not recognized"
                                )

                                st.code(
                                    text,
                                    language=None
                                )

                                status = plate["status"]

                                if status == "Text Extracted":

                                    st.success(
                                        "Text extracted — verify "
                                        "against the original plate."
                                    )

                                elif status == "Needs Review":

                                    st.warning(
                                        "Low OCR confidence. "
                                        "Manual review recommended."
                                    )

                                else:

                                    st.error(
                                        "Plate detected, but text "
                                        "could not be recognized."
                                    )

                                # ------------------
                                # DETECTION SCORE
                                # ------------------

                                detection_score = float(
                                    plate["detection_confidence"]
                                )

                                st.write(
                                    f"Detection confidence: "
                                    f"**{detection_score:.2%}**"
                                )

                                st.progress(
                                    max(
                                        0.0,
                                        min(1.0, detection_score)
                                    )
                                )

                                # ------------------
                                # OCR SCORE
                                # ------------------

                                ocr_score = float(
                                    plate["ocr_confidence"]
                                )

                                st.write(
                                    f"OCR confidence: "
                                    f"**{ocr_score:.2%}**"
                                )

                                st.progress(
                                    max(
                                        0.0,
                                        min(1.0, ocr_score)
                                    )
                                )

                                # ------------------
                                # FORMAT VALIDATION
                                # ------------------

                                if plate["format_valid"]:

                                    st.info(
                                        "Indian format match: "
                                        + plate["plate_type"]
                                    )

                                else:

                                    st.caption(
                                        "Does not match the "
                                        "supported Indian plate "
                                        "patterns."
                                    )

                                st.caption(
                                    "Format matching is not "
                                    "government registration "
                                    "verification."
                                )

                                # ------------------
                                # PREPROCESSING
                                # ------------------

                                st.caption(
                                    "Preprocessing: "
                                    + str(
                                        plate["preprocessing"]
                                        or "None"
                                    )
                                )

                                if "ocr_time_ms" in plate:

                                    st.caption(
                                        f"OCR processing time: "
                                        f"{plate['ocr_time_ms']:.2f} ms"
                                    )

                                # ------------------
                                # ALTERNATIVE OCR
                                # PREDICTIONS
                                # ------------------

                                candidates = plate.get(
                                    "candidates",
                                    []
                                )

                                if candidates:

                                    with st.expander(
                                        "Alternative OCR predictions",
                                        expanded=False
                                    ):

                                        st.caption(
                                            "Predictions generated "
                                            "using different image "
                                            "preprocessing methods."
                                        )

                                        candidate_rows = []

                                        sorted_candidates = sorted(
                                            candidates,
                                            key=lambda item: item[
                                                "ocr_confidence"
                                            ],
                                            reverse=True
                                        )

                                        for candidate in sorted_candidates:

                                            candidate_rows.append({
                                                "Method": candidate[
                                                    "method"
                                                ],
                                                "Prediction": candidate[
                                                    "plate_number"
                                                ],
                                                "Confidence": (
                                                    f"{candidate['ocr_confidence']:.2%}"
                                                ),
                                                "Format Match": (
                                                    "Yes"
                                                    if candidate["format_valid"]
                                                    else "No"
                                                )
                                            })

                                        st.dataframe(
                                            candidate_rows,
                                            hide_index=True,
                                            width="stretch"
                                        )

                                        st.caption(
                                            "The highest-confidence "
                                            "prediction is selected. "
                                            "Confidence does not "
                                            "guarantee correctness."
                                        )

                # ----------------------------------
                # DOWNLOAD RESULTS
                # ----------------------------------

                st.divider()

                st.subheader("Download results")

                d1, d2, d3 = st.columns(3)

                with d1:

                    st.download_button(
                        "Annotated image",
                        data=encode_image(
                            result["annotated_image"]
                        ),
                        file_name="platevision_result.png",
                        mime="image/png",
                        width="stretch"
                    )

                with d2:

                    st.download_button(
                        "CSV report",
                        data=export_csv(result),
                        file_name="platevision_report.csv",
                        mime="text/csv",
                        disabled=not bool(result["plates"]),
                        width="stretch"
                    )

                with d3:

                    st.download_button(
                        "JSON report",
                        data=export_json(result),
                        file_name="platevision_report.json",
                        mime="application/json",
                        width="stretch"
                    )


# ==================================================
# MODEL PERFORMANCE
# ==================================================

with performance_tab:

    st.subheader("Model evaluation")

    detection = metadata.get(
        "detection_metrics",
        {}
    )

    dataset = metadata.get(
        "dataset",
        {}
    )

    ocr = metadata.get(
        "ocr_metrics",
        {}
    )

    pipeline_metrics = metadata.get(
        "pipeline_metrics",
        {}
    )

    if detection:

        st.caption(
            "Detection metrics measured on the "
            "held-out test dataset."
        )

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Precision",
            format_metric(
                detection.get("precision"),
                ".2%"
            )
        )

        m2.metric(
            "Recall",
            format_metric(
                detection.get("recall"),
                ".2%"
            )
        )

        m3.metric(
            "F1 Score",
            format_metric(
                detection.get("f1_score"),
                ".2%"
            )
        )

        m4, m5 = st.columns(2)

        m4.metric(
            "mAP50",
            format_metric(
                detection.get("map50"),
                ".2%"
            )
        )

        m5.metric(
            "mAP50-95",
            format_metric(
                detection.get("map50_95"),
                ".2%"
            )
        )

        st.divider()

        # ------------------------------------------
        # DATASET DISTRIBUTION
        # ------------------------------------------

        st.subheader("Dataset distribution")

        t1, t2, t3 = st.columns(3)

        t1.metric(
            "Training images",
            dataset.get(
                "training_images",
                "Not available"
            )
        )

        t2.metric(
            "Validation images",
            dataset.get(
                "validation_images",
                "Not available"
            )
        )

        t3.metric(
            "Testing images",
            dataset.get(
                "testing_images",
                "Not available"
            )
        )

        st.caption(
            "The dataset is relatively small. "
            "These results should not be interpreted "
            "as production-level performance."
        )

        st.divider()

        # ------------------------------------------
        # OCR PERFORMANCE
        # ------------------------------------------

        st.subheader("OCR performance")

        o1, o2 = st.columns(2)

        coverage = ocr.get(
            "recognition_coverage_percent"
        )

        average_confidence = ocr.get(
            "average_confidence_percent"
        )

        o1.metric(
            "Recognition coverage",
            (
                f"{coverage:.2f}%"
                if coverage is not None
                else "Not available"
            )
        )

        o2.metric(
            "Average OCR confidence",
            (
                f"{average_confidence:.2f}%"
                if average_confidence is not None
                else "Not available"
            )
        )

        st.warning(
            "Recognition coverage measures whether "
            "text was extracted. It does not measure "
            "whether the extracted text is correct."
        )

        st.write(
            "**Exact match accuracy:** Not evaluated"
        )

        st.write(
            "**Character Error Rate:** Not evaluated"
        )

        st.caption(
            "These OCR metrics were collected using "
            "the original Colab pipeline. "
            "The updated OCR preprocessing pipeline "
            "requires separate evaluation."
        )

        st.divider()

        # ------------------------------------------
        # BENCHMARK PERFORMANCE
        # ------------------------------------------

        st.subheader("Benchmark performance")

        processing_ms = pipeline_metrics.get(
            "average_processing_ms"
        )

        st.metric(
            "Colab GPU processing time",
            (
                f"{processing_ms:.2f} ms"
                if processing_ms is not None
                else "Not available"
            )
        )

        st.caption(
            "This benchmark used the original "
            "four-variant OCR pipeline on "
            "Google Colab GPU. Local CPU performance "
            "and updated OCR processing times "
            "will differ."
        )

    else:

        st.info(
            "Model metadata is not available."
        )


# ==================================================
# ABOUT PROJECT
# ==================================================

with about_tab:

    st.subheader("About PlateVision AI")

    st.markdown("""
    PlateVision AI is a computer vision prototype
    for automatic license plate detection and
    optical character recognition.

    ### Technology stack

    - Python
    - YOLO11 Nano
    - PyTorch
    - EasyOCR
    - OpenCV
    - Streamlit
    - Google Colab
    - VS Code

    ### AI workflow

    1. Upload a vehicle image.
    2. Detect license plates using YOLO11.
    3. Extract detected plate regions.
    4. Apply image preprocessing.
    5. Recognize text using EasyOCR.
    6. Clean and validate plate patterns.
    7. Compare alternative OCR predictions.
    8. Display and export results.

    ### OCR preprocessing methods

    - Original image upscaling
    - Grayscale conversion
    - Contrast enhancement
    - Image sharpening
    - Otsu thresholding
    - Adaptive thresholding

    ### OCR processing modes

    **Fast Mode**

    Uses one preprocessing variant for faster
    processing.

    **Balanced Mode**

    Uses two initial preprocessing variants.
    Additional variants are attempted when
    OCR confidence is low.

    **Thorough Mode**

    Uses all six preprocessing variants to
    generate alternative predictions.

    ### Dataset

    Car Plate Detection dataset by Andrew MVD,
    obtained through Kaggle.

    Exact duplicate images and conflicting
    annotations were excluded before training.

    ### Intended use

    Educational demonstration and portfolio
    computer vision project.

    This application is not intended for traffic
    enforcement or automated legal decisions.
    """)

    st.subheader("Known limitations")

    default_limitations = [
        "Small training and testing dataset.",
        "OCR exact match accuracy has not been evaluated.",
        "Indian-specific recognition accuracy has not been evaluated.",
        "Low-resolution and blurry images may fail.",
        "Indian plate format validation is heuristic.",
        "Special registration formats are not fully covered.",
        "Confidence scores do not guarantee correct results.",
        "CPU processing may take several seconds."
    ]

    limitations = list(
        metadata.get("limitations", [])
    ) + default_limitations

    for limitation in dict.fromkeys(limitations):

        st.markdown(f"- {limitation}")


# ==================================================
# FOOTER
# ==================================================

st.markdown(
    """
    <div class="app-footer">
        PlateVision AI · Computer Vision Portfolio Project
        <br>
        Powered by YOLO11, EasyOCR and OpenCV
    </div>
    """,
    unsafe_allow_html=True
)
