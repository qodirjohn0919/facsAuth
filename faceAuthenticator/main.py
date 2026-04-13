import cv2
import numpy as np
import sqlite3
from tkinter import Tk, Label, Button, Entry, Toplevel, Canvas, messagebox
from tkinter import ttk
from PIL import Image, ImageTk

# Database Setup
DB_NAME = "face_auth.db"


def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE,
                    face_encoding BLOB
                )''')
    conn.commit()
    conn.close()


# Add a new user to the database
def add_user(username, face_encoding):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    try:
        c.execute("INSERT INTO users (username, face_encoding) VALUES (?, ?)",
                  (username, face_encoding.tobytes()))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        conn.close()
        return False


# Authenticate a user by comparing face encodings
def authenticate_user(face_encoding):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT username, face_encoding FROM users")
    rows = c.fetchall()
    for username, stored_encoding in rows:
        stored_encoding_np = np.frombuffer(stored_encoding, dtype=np.float64)
        distance = np.linalg.norm(face_encoding - stored_encoding_np)
        similarity = (1 - distance / np.linalg.norm(face_encoding)) * 100  # Similarity percentage
        if similarity >= 60:  # Threshold for similarity
            conn.close()
            return username, similarity
    conn.close()
    return None, 0


# GUI Application
class FaceAuthApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Facial Recognition Authentication")
        self.root.geometry("500x400")
        self.root.configure(bg="#f0f4f7")

        style = ttk.Style()
        style.configure("TButton", font=("Arial", 12), padding=10, background="#4CAF50", foreground="white")
        style.configure("TLabel", background="#f0f4f7", font=("Arial", 12))

        Label(self.root, text="Face Authentication System", font=("Arial Bold", 20), bg="#f0f4f7", fg="#333").pack(pady=20)

        self.username_label = Label(self.root, text="Username:")
        self.username_label.pack(pady=5)
        self.username_entry = ttk.Entry(self.root, font=("Arial", 12))
        self.username_entry.pack(pady=5)

        self.register_button = ttk.Button(self.root, text="Register", command=self.open_register_window)
        self.register_button.pack(pady=10)

        self.login_button = ttk.Button(self.root, text="Login", command=self.open_login_window)
        self.login_button.pack(pady=10)

        self.exit_button = ttk.Button(self.root, text="Exit", command=self.root.quit)
        self.exit_button.pack(pady=10)

    def open_register_window(self):
        username = self.username_entry.get()
        if not username:
            messagebox.showerror("Error", "Please enter a username.")
            return

        register_window = Toplevel(self.root)
        register_window.title("Register Face")
        register_window.geometry("800x600")
        register_window.configure(bg="#f0f4f7")

        Label(register_window, text="Register Your Face", font=("Arial Bold", 18), bg="#f0f4f7").pack(pady=10)

        canvas = Canvas(register_window, width=800, height=500, bg="black")
        canvas.pack()

        self.capture_and_display(canvas, register_window, lambda face_encoding: self.save_face(face_encoding, username, register_window))

    def save_face(self, face_encoding, username, window):
        if face_encoding is not None:
            success = add_user(username, face_encoding)
            if success:
                messagebox.showinfo("Success", f"User {username} registered successfully!")
                window.destroy()
            else:
                messagebox.showerror("Error", "Username already exists!")
        else:
            messagebox.showerror("Error", "No face detected. Please try again.")

    def open_login_window(self):
        login_window = Toplevel(self.root)
        login_window.title("Login Face")
        login_window.geometry("800x600")
        login_window.configure(bg="#f0f4f7")

        Label(login_window, text="Authenticate Your Face", font=("Arial Bold", 18), bg="#f0f4f7").pack(pady=10)

        canvas = Canvas(login_window, width=800, height=500, bg="black")
        canvas.pack()

        self.capture_and_display(canvas, login_window, self.check_face)

    def check_face(self, face_encoding):
        if face_encoding is not None:
            username, similarity = authenticate_user(face_encoding)
            if username:
                messagebox.showinfo("Success", f"Welcome back, {username}! (Similarity: {similarity:.2f}%)")
            else:
                messagebox.showerror("Error", "Authentication failed! No match found.")
        else:
            messagebox.showerror("Error", "No face detected. Please try again.")

    def capture_and_display(self, canvas, window, callback):
        video_capture = cv2.VideoCapture(0)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        face_encoding = None

        def update_frame():
            nonlocal face_encoding
            ret, frame = video_capture.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    face_image = frame[y:y + h, x:x + w]
                    face_encoding = np.mean(face_image, axis=(0, 1))  # Simplified face encoding

                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img).resize((800, 500))
                imgtk = ImageTk.PhotoImage(image=img)
                canvas.create_image(0, 0, anchor="nw", image=imgtk)
                canvas.image = imgtk

            if not window.winfo_exists():
                video_capture.release()
                return
            canvas.after(10, update_frame)

        def capture():
            video_capture.release()
            window.destroy()
            callback(face_encoding)

        ttk.Button(window, text="Capture Face", command=capture).pack(pady=10)
        update_frame()


if __name__ == "__main__":
    init_db()
    root = Tk()
    app = FaceAuthApp(root)
    root.mainloop()
