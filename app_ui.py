import tkinter as tk
from tkinter import filedialog, ttk
import tensorflow as tf
from PIL import Image, ImageTk
import numpy as np

# --- AI Model Setup ---
print("Waqt lagega, powerful AI model load ho raha hai...")
# Make sure emotion_classifier.h5 is in the same folder
model = tf.keras.models.load_model('emotion_classifier.h5')
class_names = ['Happy', 'Sad', 'Neutral'] 
print("Model Load Hogaya! Ab testing shuru karein.")

# --- Professional Color Palette ---
COLOR_PRIMARY = "#2c3e50"     # Dark slate blue
COLOR_SECONDARY = "#ecf0f1"   # Light grey
COLOR_ACCENT = "#27ae60"      # Deep green
COLOR_TEXT = "#ffffff"       
COLOR_FRAME_BG = "#ffffff"   

# --- Initialize Main Application ---
app = tk.Tk()
app.title("Apexcify AI - Emotion Classifier Pro")
app.geometry("800x650") # Thori height barha di hai footer ke liye
app.configure(bg=COLOR_SECONDARY)

current_pil_image = None
image_label = None
result_text_var = tk.StringVar()
confidence_text_var = tk.StringVar()

# --- Functions ---

def update_progress_bar(confidence):
    """Visual bar for confidence level."""
    progress_bar.delete("progress")
    app.update_idletasks()
    bar_width = int((confidence / 100) * 200)
    progress_bar.create_rectangle(0, 0, bar_width, 20, fill=COLOR_ACCENT, outline="", tags="progress")
    progress_bar.create_text(100, 10, text=f"{confidence:.2f}%", fill="white", font=("Helvetica", 10, "bold"), tags="progress")

def process_and_display_image(image_path):
    """Displays the image in the UI frame."""
    global current_pil_image, image_label
    img = Image.open(image_path)
    img_width, img_height = img.size
    ratio = min(350 / img_width, 300 / img_height)
    new_width = int(img_width * ratio)
    new_height = int(img_height * ratio)
    
    resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    current_pil_image = img # Keep original for high-quality resize later
    
    img_tk = ImageTk.PhotoImage(resized_img)
    image_label.config(image=img_tk, text="")
    image_label.image = img_tk
    
    result_text_var.set("Image Loaded. Click 'Analyze Emotion'...")
    confidence_text_var.set("")
    update_progress_bar(0)
    analyze_btn.config(state=tk.NORMAL)

def upload_image():
    file_path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image Files", "*.png;*.jpg;*.jpeg")]
    )
    if file_path:
        process_and_display_image(file_path)

def analyze_emotion():
    """Performs AI inference with fixed 224x224 shape."""
    if current_pil_image is None:
        return
        
    # FIXED: Changed from 160 to 224 to match your training shape
    img_inference = current_pil_image.resize((224, 224), Image.Resampling.LANCZOS)
    img_array = tf.keras.preprocessing.image.img_to_array(img_inference)
    img_array = img_array / 255.0 
    img_array = np.expand_dims(img_array, axis=0) 

    # Prediction
    prediction = model.predict(img_array)
    # If your model already has softmax, use prediction[0] directly
    # Otherwise, this softmax ensures we get percentages
    score = tf.nn.softmax(prediction[0]).numpy()
    predicted_class_index = np.argmax(score)
    confidence = score[predicted_class_index] * 100
    
    result_text_var.set(f"PREDICTED EMOTION: {class_names[predicted_class_index].upper()}")
    confidence_text_var.set(f"Confidence Level")
    update_progress_bar(confidence)
    analyze_btn.config(state=tk.DISABLED)

# --- UI Layout ---

header_frame = tk.Frame(app, bg=COLOR_PRIMARY, height=80)
header_frame.pack(fill=tk.X, side=tk.TOP)
header_frame.pack_propagate(False)
tk.Label(header_frame, text="Apexcify AI - Emotion Detector", fg=COLOR_TEXT, bg=COLOR_PRIMARY, font=("Helvetica", 22, "bold")).pack(pady=15)

main_content = tk.Frame(app, bg=COLOR_SECONDARY)
main_content.pack(expand=True, fill=tk.BOTH, padx=30, pady=20)

# Left: Image Display
left_panel = tk.Frame(main_content, bg=COLOR_SECONDARY)
left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 20))

image_card = tk.Frame(left_panel, bg=COLOR_FRAME_BG, bd=1, relief=tk.SOLID)
image_card.pack(pady=(0, 15))
image_label = tk.Label(image_card, text="No Image Selected", font=("Helvetica", 10), bg=COLOR_FRAME_BG, height=18, width=40)
image_label.pack(padx=5, pady=5)

style = ttk.Style()
style.configure("TButton", font=("Helvetica", 11, "bold"))
upload_btn = ttk.Button(left_panel, text="Step 1: Upload Image", command=upload_image)
upload_btn.pack(fill=tk.X, ipady=5)

# Right: Results
right_panel = tk.Frame(main_content, bg=COLOR_SECONDARY)
right_panel.pack(side=tk.LEFT, expand=True, fill=tk.BOTH)

tk.Label(right_panel, text="Analysis Panel", font=("Helvetica", 16, "bold"), bg=COLOR_SECONDARY, fg=COLOR_PRIMARY).pack(pady=(0, 20), anchor=tk.W)

analyze_btn = ttk.Button(right_panel, text="Step 2: Analyze Emotion", command=analyze_emotion, state=tk.DISABLED)
analyze_btn.pack(fill=tk.X, ipady=10, pady=(0, 20))

results_card = tk.Frame(right_panel, bg=COLOR_FRAME_BG, bd=1, relief=tk.SOLID)
results_card.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

tk.Label(results_card, text="Detection Output", font=("Helvetica", 12, "bold"), bg=COLOR_FRAME_BG, fg="#34495e").pack(pady=10)
result_label = tk.Label(results_card, textvariable=result_text_var, font=("Helvetica", 15, "bold"), bg=COLOR_FRAME_BG, fg=COLOR_ACCENT)
result_label.pack(pady=10)
result_text_var.set("Ready for Analysis")

confidence_label = tk.Label(results_card, textvariable=confidence_text_var, font=("Helvetica", 11), bg=COLOR_FRAME_BG, fg="#7f8c8d")
confidence_label.pack(pady=(10, 0))

progress_bar = tk.Canvas(results_card, width=200, height=20, bg="#ecf0f1", highlightthickness=0)
progress_bar.pack(pady=5)

footer = tk.Label(app, text="Developed by Naila Fateh Muhammad | 6th Semester Student | Apexcify Technologys Intern", 
                  fg="#95a5a6", bg=COLOR_SECONDARY, font=("Helvetica", 9, "italic"))
footer.pack(side=tk.BOTTOM, pady=10)

app.mainloop()