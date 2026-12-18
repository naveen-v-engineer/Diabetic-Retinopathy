"""Local Streamlit interface for the RetinaGrade academic demonstration."""

from pathlib import Path

import streamlit as st

from inference import GRADE_NAMES, ModelError, RetinaGrade, model_path
from preprocessing import MAX_UPLOAD_MB, ImageInputError, decode_image

TITLE = "Diabetic Retinopathy Detection System"
GRADE_EXPLANATIONS = (
    "This grade represents a retina with no visible signs of diabetic retinopathy.",
    "Mild nonproliferative diabetic retinopathy is characterized by tiny bulges in retinal blood vessels called microaneurysms.",
    "Moderate nonproliferative diabetic retinopathy can include additional changes, such as small areas of bleeding in the retina.",
    "Severe nonproliferative diabetic retinopathy involves extensive changes in the retina's small blood vessels.",
    "Proliferative diabetic retinopathy is characterized by the growth of abnormal new blood vessels in or around the retina.",
)


@st.cache_resource(show_spinner=False)
def load_model(path: Path) -> RetinaGrade:
    return RetinaGrade(path)


def main() -> None:
    st.set_page_config(page_title=TITLE)
    st.title(TITLE)
    st.warning("For academic use only. This application is not a medical diagnosis tool.")
    uploaded = st.file_uploader(
        "Upload a retinal fundus photograph",
        type=["jpg", "jpeg", "png"],
        max_upload_size=MAX_UPLOAD_MB,
    )
    if uploaded is None:
        st.button("Analyze Image", disabled=True)
        return

    try:
        image = decode_image(uploaded.getvalue())
    except ImageInputError as exc:
        st.error(str(exc))
        st.button("Analyze Image", disabled=True)
        return

    preview = image.copy()
    preview.thumbnail((768, 768))
    st.image(preview, caption="Uploaded fundus photograph")
    if not st.button("Analyze Image", type="primary"):
        return

    with st.spinner("Analyzing image on CPU…"):
        try:
            prediction = load_model(model_path()).predict(image)
        except (ImageInputError, ModelError) as exc:
            st.error(str(exc))
            return

    st.subheader(f"Grade {prediction.grade} · {GRADE_NAMES[prediction.grade]}")
    score_column, time_column = st.columns(2)
    score_column.metric("Model prediction score", f"{prediction.score:.1%}")
    time_column.metric("CPU inference time", f"{prediction.inference_ms:.0f} ms")
    st.caption("The score is the model’s softmax output for the chosen grade.")
    st.write(GRADE_EXPLANATIONS[prediction.grade])


if __name__ == "__main__":
    main()
