# ============================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================

import os
import tempfile

import cv2
import streamlit as st
from ultralytics import YOLO


# ============================================
# 2. CONFIGURE THE STREAMLIT PAGE
# ============================================

st.set_page_config(
    page_title="Vehicle Detection and Counting",
    page_icon="🚗",
    layout="wide"
)


# ============================================
# 3. LOAD THE YOLO MODEL
# ============================================

@st.cache_resource
def load_model():
    # Keep yolov8s.pt in the same folder as app.py.
    # Use yolov8n.pt instead if you need faster processing.
    return YOLO("yolov8s.pt")


try:
    model = load_model()
except Exception as error:
    st.error("Could not load yolov8s.pt. Check that it is in the project folder.")
    st.exception(error)
    st.stop()


# ============================================
# 4. DISPLAY THE APPLICATION HEADER
# ============================================

st.title("Vehicle Detection and Counting System")
st.write(
    "Upload a traffic video to detect, track, and count "
    "cars, motorcycles, buses, and trucks."
)


# ============================================
# 5. INITIALIZE SESSION STATE
# ============================================

# Session state preserves counts and video progress across Streamlit reruns.
defaults = {
    "processing": False,
    "finished": False,
    "stopped": False,
    "video": None,
    "writer": None,
    "input_path": None,
    "output_path": None,
    "fps": 25.0,
    "total_frames": 0,
    "frame_number": 0,
    "counted_vehicles": None,
    "last_frame": None,
    "uploaded_name": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================
# 6. DEFINE HELPER FUNCTIONS
# ============================================

def get_total_count():
    # Add the number of unique IDs across all vehicle categories.
    return sum(
        len(ids) for ids in st.session_state.counted_vehicles.values()
    )


def release_video_resources():
    # Release OpenCV resources safely.
    if st.session_state.video is not None:
        st.session_state.video.release()
        st.session_state.video = None

    if st.session_state.writer is not None:
        st.session_state.writer.release()
        st.session_state.writer = None


def cleanup_temp_files():
    # Remove temporary input and output files.
    for key in ["input_path", "output_path"]:
        file_path = st.session_state.get(key)

        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass

        st.session_state[key] = None


def show_final_results():
    # Show total vehicles and the category-wise breakdown.
    counts = st.session_state.counted_vehicles

    car_count = len(counts["Car"])
    bike_count = len(counts["Motorcycle"])
    bus_count = len(counts["Bus"])
    truck_count = len(counts["Truck"])
    total_count = car_count + bike_count + bus_count + truck_count

    st.subheader("Final Traffic Analysis")
    st.metric("Total Vehicles Detected", total_count)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Cars", car_count)
    col2.metric("Bikes", bike_count)
    col3.metric("Buses", bus_count)
    col4.metric("Trucks", truck_count)

    st.write(
        f"Cars detected: **{car_count}**  \\n"
        f"Motorcycles detected: **{bike_count}**  \\n"
        f"Buses detected: **{bus_count}**  \\n"
        f"Trucks detected: **{truck_count}**  \\n\\n"
        f"**Total unique tracked vehicles: {total_count}**"
    )

    st.caption(
        "Counts are based on unique ByteTrack IDs. If tracking loses an ID "
        "and assigns a new one, the same physical vehicle may be counted "
        "more than once. Standard COCO YOLO models do not have a separate "
        "auto-rickshaw class."
    )

    # Display and offer the processed video if an output file exists.
    output_path = st.session_state.output_path

    if output_path and os.path.exists(output_path):
        st.subheader("Processed Video")

        with open(output_path, "rb") as output_file:
            video_bytes = output_file.read()

        st.video(video_bytes)

        st.download_button(
            "Download Processed Video",
            data=video_bytes,
            file_name="vehicle_detection_output.mp4",
            mime="video/mp4"
        )


# ============================================
# 7. CREATE THE VIDEO UPLOAD CONTROL
# ============================================

uploaded_video = st.file_uploader(
    "Upload a traffic video",
    type=["mp4", "avi", "mov", "mkv"]
)


# ============================================
# 8. INITIALIZE VIDEO PROCESSING
# ============================================

if uploaded_video is not None:

    # Start a fresh processing session when a new file is selected.
    if st.session_state.uploaded_name != uploaded_video.name:
        if st.session_state.video is not None or st.session_state.writer is not None:
            release_video_resources()

        cleanup_temp_files()

        st.session_state.processing = False
        st.session_state.finished = False
        st.session_state.stopped = False
        st.session_state.frame_number = 0
        st.session_state.counted_vehicles = None
        st.session_state.last_frame = None
        st.session_state.uploaded_name = uploaded_video.name

    if not st.session_state.processing and not st.session_state.finished:
        if st.button("Start Vehicle Detection", type="primary"):

            try:
                # Save the uploaded video to a temporary file for OpenCV.
                suffix = os.path.splitext(uploaded_video.name)[1] or ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_input:
                    temp_input.write(uploaded_video.getvalue())
                    st.session_state.input_path = temp_input.name

                # Open the uploaded video.
                cap = cv2.VideoCapture(st.session_state.input_path)

                if not cap.isOpened():
                    cap.release()
                    raise RuntimeError("OpenCV could not open the uploaded video.")

                st.session_state.video = cap
                st.session_state.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                st.session_state.total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                # Create a temporary file for the processed video.
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_output:
                    st.session_state.output_path = temp_output.name

                # Initialize the output video writer.
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    st.session_state.output_path,
                    fourcc,
                    st.session_state.fps,
                    (640, 360)
                )

                if not writer.isOpened():
                    writer.release()
                    raise RuntimeError("Could not create the processed video.")

                st.session_state.writer = writer

                # Store unique tracking IDs separately by vehicle category.
                st.session_state.counted_vehicles = {
                    "Car": set(),
                    "Motorcycle": set(),
                    "Bus": set(),
                    "Truck": set()
                }

                st.session_state.frame_number = 0
                st.session_state.finished = False
                st.session_state.stopped = False
                st.session_state.processing = True

                st.rerun()

            except Exception as error:
                release_video_resources()
                cleanup_temp_files()
                st.error("Could not start video processing.")
                st.exception(error)


# ============================================
# 9. PROCESS VIDEO IN SMALL BATCHES
# ============================================

# A fragment reruns periodically. Each run processes a small batch of frames,
# allowing the Stop button to remain responsive between batches.
@st.fragment(run_every=0.2)
def video_processing_panel():

    if st.session_state.processing:

        # The Stop button is checked before processing the next batch.
        if st.button("Stop and Show Results", type="secondary"):
            st.session_state.processing = False
            st.session_state.stopped = True
            release_video_resources()
            st.rerun()

        # Process a small batch, then yield control back to Streamlit.
        frames_per_batch = 5
        frames_processed_in_batch = 0

        try:
            while (
                frames_processed_in_batch < frames_per_batch
                and st.session_state.processing
            ):

                success, frame = st.session_state.video.read()

                if not success:
                    st.session_state.processing = False
                    st.session_state.finished = True
                    release_video_resources()
                    break

                st.session_state.frame_number += 1
                frames_processed_in_batch += 1

                # Resize each frame to the output dimensions.
                frame = cv2.resize(frame, (640, 360))

                # Run YOLO detection and ByteTrack tracking.
                results = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=0.25,
                    imgsz=640,
                    verbose=False
                )

                boxes = results[0].boxes

                # Add each detected vehicle's tracking ID to its category set.
                if boxes is not None and boxes.id is not None:

                    for box in boxes:
                        class_id = int(box.cls[0])
                        track_id = int(box.id[0])

                        class_names = {
                            2: "Car",
                            3: "Motorcycle",
                            5: "Bus",
                            7: "Truck"
                        }

                        if class_id in class_names:
                            vehicle_name = class_names[class_id]
                            st.session_state.counted_vehicles[
                                vehicle_name
                            ].add(track_id)

                            # Draw the bounding box and tracking label.
                            x1, y1, x2, y2 = map(
                                int,
                                box.xyxy[0].tolist()
                            )

                            cv2.rectangle(
                                frame,
                                (x1, y1),
                                (x2, y2),
                                (0, 255, 0),
                                2
                            )

                            cv2.putText(
                                frame,
                                f"{vehicle_name} ID:{track_id}",
                                (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 255, 0),
                                2
                            )

                # Calculate and display the running total on the frame.
                total_count = get_total_count()

                cv2.rectangle(
                    frame,
                    (10, 10),
                    (330, 55),
                    (0, 0, 0),
                    -1
                )

                cv2.putText(
                    frame,
                    f"Total Vehicles: {total_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # Save the processed frame.
                st.session_state.writer.write(frame)

                # Keep the latest processed frame for the preview.
                st.session_state.last_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

            # Display the latest frame and current results.
            if st.session_state.last_frame is not None:
                st.image(
                    st.session_state.last_frame,
                    caption="Latest processed frame",
                    use_container_width=True
                )

            current_total = get_total_count()

            st.metric("Vehicles counted so far", current_total)

            if st.session_state.total_frames > 0:
                progress = min(
                    st.session_state.frame_number
                    / st.session_state.total_frames,
                    1.0
                )
                st.progress(progress)

            st.write(
                f"Frames processed: {st.session_state.frame_number}"
                + (
                    f" / {st.session_state.total_frames}"
                    if st.session_state.total_frames > 0
                    else ""
                )
            )

        except Exception as error:
            st.session_state.processing = False
            release_video_resources()
            st.error("An error occurred during video processing.")
            st.exception(error)

    # Show final or partial results after processing ends or is stopped.
    if st.session_state.finished or st.session_state.stopped:

        if st.session_state.stopped:
            st.warning("Processing stopped. Showing results collected so far.")
        else:
            st.success("Video processing completed.")

        show_final_results()


# ============================================
# 10. DISPLAY THE PROCESSING PANEL
# ============================================

if st.session_state.processing or st.session_state.finished or st.session_state.stopped:
    video_processing_panel()
