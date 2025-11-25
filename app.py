import streamlit as st
import os
import time
from ppe_processor import process_video

st.title("PPE Detection Dashboard")
st.write(
    "Upload a video and run PPE safety analysis"
    "Get your video detected with the PPE Safety "
)


uploaded_video = st.file_uploader("Upload video", type=["mp4", "mov", "avi"])


conf = st.slider("Confidence Threshold", 0.1, 1.0, 0.5)

if uploaded_video:
    if st.button("Process Video"):
        with open("input_video.mp4", "wb") as f:
            f.write(uploaded_video.read())
        model_path = "yolo_m_80.pt"
        st.info("Processing video... please wait.")

        violations = process_video(
            model_path=model_path,
            input_path="input_video.mp4",
            output_path="output.mp4",
            window=10,
            threshold=6,
            conf_threshold=conf,
            use_bytetrack=False,
        )

        st.success("Processing complete!")

        time.sleep(1)

        if not os.path.exists("output.mp4"):
            st.error("Output video was not created!")
        else:
            st.subheader("Processed Output Video")
            with open("output.mp4", "rb") as vid_file:
                st.video(vid_file.read())

            st.subheader("Detected PPE Violations")
            st.write(violations if violations else "No violations detected.")

            with open("output.mp4", "rb") as f:
                st.download_button(
                    "Download Processed Video", f, file_name="ppe_output.mp4"
                )
