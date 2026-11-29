"""
app.py  (extension)
Tkinter application that integrates every module.
Pages: Home | Register New User | Start Face Recognition | View Registered Users |
       Delete Registered User | Exit

Run:  python app.py
"""

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"]= "TRUE"
import tensorflow as tf
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
from PIL import Image, ImageTk

import database
from config import MODEL_PATH, NUM_ENROLL_IMAGES
from face_detection import open_camera

SIDEBAR_BG = "#1f2937"
ACCENT = "#2563eb"


# ---------------------------------------------------------------------------
# Base pages
# ---------------------------------------------------------------------------
class Page(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=20)
        self.app = app

    def heading(self, text):
        ttk.Label(self, text=text, style="Title.TLabel").pack(anchor="w", pady=(0, 12))

    def on_show(self):
        pass

    def on_hide(self):
        pass


class VideoPage(Page):
    """A page that shows a live webcam feed inside the window."""

    def __init__(self, master, app):
        super().__init__(master, app)
        self.cap = None
        self.running = False
        self._photo = None
        self.video_label = ttk.Label(self, anchor="center", text="Camera is off", relief="groove")

    def start_camera(self):
        self.cap = open_camera()
        if not self.cap.isOpened():
            self.cap = None
            messagebox.showerror("Camera", "Could not open the webcam.\nCheck CAMERA_INDEX in config.py "
                                           "and that no other app is using the camera.")
            return False
        self.running = True
        self._loop()
        return True

    def stop_camera(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.video_label.configure(image="", text="Camera is off")
        self._photo = None

    def _loop(self):
        if not self.running or self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok:
            out = self.handle_frame(cv2.flip(frame, 1))
            if self.running and out is not None:
                img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
                img.thumbnail((640, 480))
                self._photo = ImageTk.PhotoImage(img)
                self.video_label.configure(image=self._photo, text="")
        if self.running:
            self.after(30, self._loop)

    def handle_frame(self, frame):
        return frame

    def on_hide(self):
        self.stop_camera()


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
class HomePage(Page):
    def __init__(self, master, app):
        super().__init__(master, app)
        self.heading("Siamese Neural Network Face Recognition")
        ttk.Label(self, wraplength=620, justify="left", text=(
            "Register your face with the webcam, then verify your identity.\n\n"
            "1. Register New User - captures face images and stores their embeddings.\n"
            "2. Start Face Recognition - compares the live face with registered users.\n"
            "3. View / Delete Registered Users - manage the stored records.")).pack(anchor="w")
        self.info = ttk.Label(self, font=("Helvetica", 11, "bold"))
        self.info.pack(anchor="w", pady=20)

    def on_show(self):
        model = "found" if os.path.exists(MODEL_PATH) else "NOT FOUND - run:  python siamese_nn.py"
        self.info.configure(text=f"Trained model (models/siamese_nn.h5): {model}\n"
                                 f"Registered users: {len(database.get_all_users())}")


class RegisterPage(VideoPage):
    def __init__(self, master, app):
        super().__init__(master, app)
        self.enroller = None
        self.heading("Register New User")
        row = ttk.Frame(self)
        row.pack(anchor="w", pady=(0, 8))
        ttk.Label(row, text="Name / ID:").pack(side="left")
        self.name_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.name_var, width=28).pack(side="left", padx=8)
        self.start_btn = ttk.Button(row, text="Start Capture", command=self.start)
        self.start_btn.pack(side="left", padx=4)
        ttk.Button(row, text="Cancel", command=self.cancel).pack(side="left", padx=4)
        self.progress = ttk.Progressbar(self, maximum=NUM_ENROLL_IMAGES, length=400)
        self.progress.pack(anchor="w", pady=4)
        self.status = ttk.Label(self, text="Enter a name and press Start Capture.")
        self.status.pack(anchor="w", pady=4)
        self.video_label.pack(fill="both", expand=True, pady=6)

    def start(self):
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Register", "Please enter a name or ID.")
            return
        if database.user_exists(name):
            messagebox.showwarning("Register", f"'{name}' is already registered.")
            return
        try:
            self.status.configure(text="Loading model, please wait...")
            self.update_idletasks()
            self.app.get_recognizer()
        except Exception as err:                       # noqa: BLE001
            self.status.configure(text="Model could not be loaded.")
            messagebox.showerror("Model", str(err))
            return
        from onboarding import Enroller
        self.enroller = Enroller(name)
        self.progress["value"] = 0
        self.stop_camera()
        if self.start_camera():
            self.start_btn.state(["disabled"])

    def handle_frame(self, frame):
        enroller = self.enroller
        if enroller is None or enroller.done:
            return frame
        annotated, status = enroller.process_frame(frame)
        self.status.configure(text=status)
        self.progress["value"] = len(enroller.faces)
        if enroller.done:
            self.after(50, self.finish)       # finish() runs once: handle_frame ignores frames when done
        return annotated

    def finish(self):
        enroller, self.enroller = self.enroller, None
        self.stop_camera()
        self.start_btn.state(["!disabled"])
        if enroller is None:
            return
        try:
            from onboarding import register_user
            register_user(enroller.name, enroller.faces, self.app.get_recognizer())
            self.status.configure(text=f"User '{enroller.name}' registered successfully.")
            messagebox.showinfo("Registration", f"User '{enroller.name}' registered successfully!")
            self.name_var.set("")
        except Exception as err:                       # noqa: BLE001
            messagebox.showerror("Registration failed", str(err))

    def cancel(self):
        self.enroller = None
        self.stop_camera()
        self.start_btn.state(["!disabled"])
        self.status.configure(text="Capture cancelled - nothing was saved.")


class RecognizePage(VideoPage):
    def __init__(self, master, app):
        super().__init__(master, app)
        self.heading("Face Recognition")
        row = ttk.Frame(self)
        row.pack(anchor="w", pady=(0, 8))
        ttk.Button(row, text="Start", command=self.start).pack(side="left", padx=4)
        ttk.Button(row, text="Stop", command=self.stop_camera).pack(side="left", padx=4)
        ttk.Label(row, text="   Distance threshold:").pack(side="left")
        self.thr_var = tk.DoubleVar(value=0.5)
        ttk.Scale(row, from_=0.05, to=2.0, variable=self.thr_var, length=200,
                  command=lambda _=None: self.thr_label.configure(text=f"{self.thr_var.get():.2f}")
                  ).pack(side="left", padx=6)
        self.thr_label = ttk.Label(row, text="0.50", width=5)
        self.thr_label.pack(side="left")
        self.status = ttk.Label(self, text="Press Start.", font=("Helvetica", 14, "bold"))
        self.status.pack(anchor="w", pady=4)
        self.video_label.pack(fill="both", expand=True, pady=6)
        self.recognizer = None

    def start(self):
        try:
            self.status.configure(text="Loading model, please wait...", foreground="black")
            self.update_idletasks()
            self.recognizer = self.app.get_recognizer()
        except Exception as err:                       # noqa: BLE001
            messagebox.showerror("Model", str(err))
            return
        self.recognizer.reload_users()
        self.thr_var.set(self.recognizer.threshold)
        self.thr_label.configure(text=f"{self.recognizer.threshold:.2f}")
        self.stop_camera()
        self.start_camera()

    def handle_frame(self, frame):
        self.recognizer.threshold = self.thr_var.get()
        annotated, results, msg = self.recognizer.process_frame(frame)
        color = "#15803d" if any(r["name"] for r in results) else ("#b91c1c" if results else "#a16207")
        self.status.configure(text=msg, foreground=color)
        return annotated


class UsersPage(Page):
    def __init__(self, master, app):
        super().__init__(master, app)
        self.heading("Registered Users")
        cols = ("id", "name", "samples", "registered")
        self.tree = ttk.Treeview(self, columns=cols, show="headings", height=14)
        for col, text, w in (("id", "ID", 60), ("name", "Name", 220),
                             ("samples", "Face samples", 120), ("registered", "Registered on", 200)):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=w)
        self.tree.pack(fill="both", expand=True)
        ttk.Button(self, text="Refresh", command=self.on_show).pack(anchor="w", pady=8)

    def on_show(self):
        self.tree.delete(*self.tree.get_children())
        for u in database.get_all_users():
            self.tree.insert("", "end", values=(u["id"], u["name"], u["num_embeddings"], u["created_at"]))


class DeletePage(Page):
    def __init__(self, master, app):
        super().__init__(master, app)
        self.heading("Delete Registered User")
        self.combo = ttk.Combobox(self, state="readonly", width=34)
        self.combo.pack(anchor="w", pady=8)
        ttk.Button(self, text="Delete selected user", command=self.delete).pack(anchor="w")

    def on_show(self):
        names = [u["name"] for u in database.get_all_users()]
        self.combo["values"] = names
        self.combo.set(names[0] if names else "")

    def delete(self):
        name = self.combo.get()
        if not name:
            messagebox.showinfo("Delete", "No user selected.")
            return
        if messagebox.askyesno("Confirm", f"Delete '{name}' and all stored face data?"):
            database.delete_user(name)
            if self.app._recognizer is not None:
                self.app._recognizer.reload_users()
            messagebox.showinfo("Delete", f"User '{name}' deleted.")
            self.on_show()


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class App(tk.Tk):
    PAGES = [("Home", HomePage), ("Register New User", RegisterPage),
             ("Start Face Recognition", RecognizePage), ("View Registered Users", UsersPage),
             ("Delete Registered User", DeletePage)]

    def __init__(self):
        super().__init__()
        self.title("Siamese Face Recognition System")
        self.geometry("1040x720")
        self.minsize(900, 640)
        self._recognizer = None

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Title.TLabel", font=("Helvetica", 20, "bold"))
        style.configure("Side.TFrame", background=SIDEBAR_BG)
        style.configure("Side.TLabel", background=SIDEBAR_BG, foreground="white", font=("Helvetica", 16, "bold"))
        style.configure("Nav.TButton", font=("Helvetica", 11), padding=10, anchor="w",
                        background=SIDEBAR_BG, foreground="white", borderwidth=0)
        style.map("Nav.TButton", background=[("active", ACCENT)])

        sidebar = ttk.Frame(self, style="Side.TFrame", width=240)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        ttk.Label(sidebar, text="Face Recognition", style="Side.TLabel").pack(pady=(24, 20), padx=16)

        container = ttk.Frame(self)
        container.pack(side="right", fill="both", expand=True)
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)

        self.pages = {}
        for label, cls in self.PAGES:
            page = cls(container, self)
            page.grid(row=0, column=0, sticky="nsew")
            self.pages[label] = page
            ttk.Button(sidebar, text=label, style="Nav.TButton",
                       command=lambda l=label: self.show(l)).pack(fill="x", padx=12, pady=3)
        ttk.Button(sidebar, text="Exit Application", style="Nav.TButton",
                   command=self.on_exit).pack(fill="x", padx=12, pady=3)

        self.current = None
        self.show("Home")
        self.protocol("WM_DELETE_WINDOW", self.on_exit)

    def show(self, label):
        if self.current:
            self.pages[self.current].on_hide()
        self.current = label
        self.pages[label].tkraise()
        self.pages[label].on_show()

    def get_recognizer(self):
        """Load the model only when first needed (TensorFlow takes a few seconds to start)."""
        if self._recognizer is None:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError("Trained model not found (models/siamese_nn.h5).\n"
                                        "Run  python siamese_nn.py  first.")
            from face_recognition_system import FaceRecognizer
            self._recognizer = FaceRecognizer()
        return self._recognizer

    def on_exit(self):
        if self.current:
            self.pages[self.current].on_hide()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
