import sys
import mediapipe as mp
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import threading
import cv2
from anti_spoofing import AntiSpoofingSystem


class AntiSpoofingGUI:
    def __init__(self, anti_spoofing_system):
        self.anti_spoofing_system = anti_spoofing_system
        self.window = tk.Tk()
        self.window.title("Anti-Spoofing System")

        # --- Student Info Inputs ---
        tk.Label(self.window, text="Student ID:").pack()
        self.student_id_entry = tk.Entry(self.window)
        self.student_id_entry.pack()

        tk.Label(self.window, text="Student Name:").pack()
        self.student_name_entry = tk.Entry(self.window)
        self.student_name_entry.pack()

        # --- Buttons ---
        self.start_button = tk.Button(
            self.window, text="Start", command=self.start_anti_spoofing
        )
        self.start_button.pack(pady=10)

        # --- Image Display ---
        self.image_label = tk.Label(self.window)
        self.image_label.pack()

        # Initialize an empty frame to avoid NoneType errors before camera starts
        blank_image = Image.new("RGB", (640, 480), "black")
        self.photo = ImageTk.PhotoImage(blank_image)
        self.image_label.config(image=self.photo)

        # Thread management
        self.thread_running = False

    def start_anti_spoofing(self):
        """Start anti-spoofing detection in a background thread."""
        student_id = self.student_id_entry.get().strip()
        student_name = self.student_name_entry.get().strip()

        if not student_id or not student_name:
            messagebox.showwarning("Warning", "Please enter both Student ID and Name")
            return

        if self.thread_running:
            messagebox.showinfo("Info", "Anti-spoofing is already running!")
            return

        # Assign student info
        self.anti_spoofing_system.student_id = student_id
        self.anti_spoofing_system.student_name = student_name

        self.thread_running = True
        thread = threading.Thread(target=self.run_anti_spoofing, daemon=True)
        thread.start()

    def run_anti_spoofing(self):
        """Run detection loop in a background thread."""
        try:
            self.anti_spoofing_system.run(self.update_frame)
        except Exception as e:
            print("❌ Error during anti-spoofing:", e)
        finally:
            self.thread_running = False

    def update_frame(self, frame):
        """Update Tkinter label with current frame."""
        try:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            im = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=im)

            # Update label safely using Tkinter's event loop
            self.image_label.after(0, lambda: self.image_label.configure(image=imgtk))
            self.image_label.imgtk = imgtk  # Keep reference
        except Exception as e:
            print("⚠️ Frame update error:", e)

    def run(self):
        self.window.mainloop()


if __name__ == "__main__":
    try:
        # Test Mediapipe before starting GUI
        hands = mp.solutions.hands.Hands()
        print("✅ Mediapipe Hands initialized successfully!")
    except Exception as e:
        print("⚠️ Mediapipe init failed:", e)

    anti_spoofing_system = AntiSpoofingSystem()
    gui = AntiSpoofingGUI(anti_spoofing_system)
    gui.run()
