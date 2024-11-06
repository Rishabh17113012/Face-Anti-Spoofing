import gradio as gr
import cv2
from anti_spoofing import AntiSpoofingSystem

# Initialize the anti-spoofing system
anti_spoofing_system = AntiSpoofingSystem()

def process_frame(image, student_id, student_name):
    # Set student details in the anti-spoofing system
    anti_spoofing_system.student_id = student_id
    anti_spoofing_system.student_name = student_name
    
    # Process the frame using the anti-spoofing system
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    anti_spoofing_system.run(lambda frame: frame)  # Modify 'run' to accept a single frame if necessary
    
    # Here you could return whether spoofing is detected, a message, or the modified frame
    return frame

iface = gr.Interface(
    fn=process_frame,
    inputs=[
        gr.Image(source="webcam", tool=None, streaming=True), 
        gr.Textbox(label="Student ID"), 
        gr.Textbox(label="Student Name")
    ],
    outputs=gr.Image()
)

iface.launch()
