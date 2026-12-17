
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw

import torch
import torch.nn as nn
from torchvision import transforms, models

# -------------------------------
# CONFIG
# -------------------------------

MODEL_PATH = Path("models/mess_food_classifier_resnet18.pth")
DEVICE = torch.device("cpu")
IMAGE_SIZE = 224

BG = "#0B1020"
PANEL = "#151D32"
WHITE = "#F8FAFC"
MUTED = "#94A3B8"
GREEN = "#22C55E"
BLUE = "#38BDF8"
PURPLE = "#A78BFA"
ORANGE = "#FB923C"

# -------------------------------
# IMAGE TRANSFORM
# -------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------------------
# LOAD MODEL
# -------------------------------

print("Loading Mess Master AI...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

class_names = checkpoint["class_names"]

model = models.resnet18(weights=None)
model.fc = nn.Linear(
    model.fc.in_features,
    len(class_names)
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Model ready!")

# -------------------------------
# MAIN WINDOW
# -------------------------------

root = tk.Tk()

root.title("Mess Master AI | Food Vision")
root.geometry("1000x760")
root.minsize(900, 700)
root.configure(bg=BG)

selected_image = None
preview_photo = None
result_photos = []

# -------------------------------
# HEADER
# -------------------------------

header = tk.Frame(root, bg=BG)
header.pack(fill="x", padx=35, pady=25)

logo = tk.Label(
    header,
    text="🍽  MESS MASTER AI",
    font=("Segoe UI", 24, "bold"),
    fg=WHITE,
    bg=BG
)
logo.pack(anchor="w")

subtitle = tk.Label(
    header,
    text="SMART FOOD RECOGNITION  •  COMPUTER VISION",
    font=("Segoe UI", 10),
    fg=BLUE,
    bg=BG
)
subtitle.pack(anchor="w", pady=5)

# -------------------------------
# MAIN CONTENT
# -------------------------------

content = tk.Frame(root, bg=BG)
content.pack(fill="both", expand=True, padx=30, pady=10)

# LEFT PANEL
left_panel = tk.Frame(
    content,
    bg=PANEL,
    width=400
)
left_panel.pack(side="left", fill="both", expand=True, padx=(0, 15))

left_panel.pack_propagate(False)

tk.Label(
    left_panel,
    text="FOOD PREVIEW",
    font=("Segoe UI", 12, "bold"),
    fg=WHITE,
    bg=PANEL
).pack(pady=(25, 5))

tk.Label(
    left_panel,
    text="Upload a meal or food crop",
    font=("Segoe UI", 10),
    fg=MUTED,
    bg=PANEL
).pack()

preview_canvas = tk.Canvas(
    left_panel,
    width=300,
    height=300,
    bg=PANEL,
    highlightthickness=0
)
preview_canvas.pack(pady=25)

preview_canvas.create_oval(
    10, 10, 290, 290,
    fill="#263653",
    outline=BLUE,
    width=4
)

preview_canvas.create_text(
    150, 150,
    text="UPLOAD\nFOOD IMAGE",
    fill=WHITE,
    font=("Segoe UI", 16, "bold"),
    justify="center"
)

# -------------------------------
# RIGHT PANEL
# -------------------------------

right_panel = tk.Frame(
    content,
    bg=PANEL,
    width=500
)
right_panel.pack(side="right", fill="both", expand=True)

tk.Label(
    right_panel,
    text="AI FOOD PREDICTIONS",
    font=("Segoe UI", 14, "bold"),
    fg=WHITE,
    bg=PANEL
).pack(pady=(25, 5))

tk.Label(
    right_panel,
    text="Top 3 categories detected",
    font=("Segoe UI", 10),
    fg=MUTED,
    bg=PANEL
).pack()

results_area = tk.Frame(right_panel, bg=PANEL)
results_area.pack(fill="both", expand=True, pady=15)

# -------------------------------
# CIRCULAR FOOD IMAGE
# -------------------------------

def circular_image(image, size):

    image = image.convert("RGB")

    image.thumbnail((size, size))

    background = Image.new(
        "RGB",
        (size, size),
        "#263653"
    )

    x = (size - image.width) // 2
    y = (size - image.height) // 2

    background.paste(image, (x, y))

    mask = Image.new(
        "L",
        (size, size),
        0
    )

    draw = ImageDraw.Draw(mask)

    draw.ellipse(
        (2, 2, size - 2, size - 2),
        fill=255
    )

    result = Image.new(
        "RGBA",
        (size, size),
        (0, 0, 0, 0)
    )

    result.paste(background, (0, 0))

    result.putalpha(mask)

    return result

# -------------------------------
# SELECT IMAGE
# -------------------------------

def choose_image():

    global selected_image, preview_photo

    path = filedialog.askopenfilename(
        title="Choose Food Image",
        filetypes=[
            ("Food Images", "*.jpg *.jpeg *.png *.webp")
        ]
    )

    if not path:
        return

    selected_image = Path(path)

    try:

        image = Image.open(path).convert("RGB")

        circular = circular_image(image, 280)

        preview_photo = ImageTk.PhotoImage(circular)

        preview_canvas.delete("all")

        preview_canvas.create_oval(
            8, 8, 292, 292,
            outline=BLUE,
            width=5
        )

        preview_canvas.create_image(
            150, 150,
            image=preview_photo
        )

        status_label.config(
            text="IMAGE READY  •  CLICK PREDICT",
            fg=GREEN
        )

        clear_results()

    except Exception as error:

        messagebox.showerror(
            "Image Error",
            str(error)
        )

# -------------------------------
# CLEAR OLD RESULTS
# -------------------------------

def clear_results():

    for widget in results_area.winfo_children():
        widget.destroy()

    result_photos.clear()

    tk.Label(
        results_area,
        text="Your food predictions\nwill appear here",
        font=("Segoe UI", 12),
        fg=MUTED,
        bg=PANEL,
        justify="center"
    ).pack(expand=True)

# -------------------------------
# DRAW LABELED CIRCLES
# -------------------------------

def show_predictions(predictions):

    global result_photos

    for widget in results_area.winfo_children():
        widget.destroy()

    colors = [
        GREEN,
        BLUE,
        PURPLE
    ]

    for rank, (food, confidence) in enumerate(predictions):

        color = colors[rank]

        circle = tk.Canvas(
            results_area,
            width=145,
            height=175,
            bg=PANEL,
            highlightthickness=0
        )

        circle.pack(side="left", padx=8, expand=True)

        circle.create_oval(
            10, 10, 135, 135,
            fill=color,
            outline=WHITE,
            width=2
        )

        circle.create_text(
            72, 55,
            text=f"{confidence:.1%}",
            fill="#0B1020",
            font=("Segoe UI", 19, "bold")
        )

        circle.create_text(
            72, 88,
            text="CONFIDENCE",
            fill="#0B1020",
            font=("Segoe UI", 8, "bold")
        )

        circle.create_text(
            72, 155,
            text=food,
            fill=WHITE,
            font=("Segoe UI", 11, "bold")
        )

        if rank == 0:

            circle.create_text(
                72, 5,
                text="TOP MATCH",
                fill=GREEN,
                font=("Segoe UI", 9, "bold")
            )

# -------------------------------
# PREDICT FOOD
# -------------------------------

def predict_food():

    if selected_image is None:

        messagebox.showwarning(
            "Select Image",
            "Please upload a food image first."
        )

        return

    try:

        image = Image.open(
            selected_image
        ).convert("RGB")

        tensor = transform(image).unsqueeze(0)

        with torch.no_grad():

            outputs = model(tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

        values, indices = torch.topk(
            probabilities,
            k=3
        )

        predictions = []

        for value, index in zip(
            values.tolist(),
            indices.tolist()
        ):

            predictions.append(
                (class_names[index], value)
            )

        show_predictions(predictions)

        confidence = predictions[0][1]

        if confidence < 0.60:

            status_label.config(
                text="LOW CONFIDENCE  •  CHECK FOOD LABEL",
                fg=ORANGE
            )

        else:

            status_label.config(
                text="FOOD RECOGNIZED  •  AI PREDICTION READY",
                fg=GREEN
            )

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            str(error)
        )

# -------------------------------
# BUTTONS
# -------------------------------

buttons = tk.Frame(root, bg=BG)
buttons.pack(pady=20)

select_button = tk.Button(
    buttons,
    text="📂  UPLOAD FOOD",
    command=choose_image,
    bg=BLUE,
    fg=BG,
    font=("Segoe UI", 12, "bold"),
    width=20,
    height=2,
    relief="flat",
    cursor="hand2"
)
select_button.pack(side="left", padx=12)

predict_button = tk.Button(
    buttons,
    text="✨  PREDICT FOOD",
    command=predict_food,
    bg=GREEN,
    fg=BG,
    font=("Segoe UI", 12, "bold"),
    width=20,
    height=2,
    relief="flat",
    cursor="hand2"
)
predict_button.pack(side="left", padx=12)

status_label = tk.Label(
    root,
    text="SYSTEM READY  •  RESNET18 MODEL LOADED",
    font=("Segoe UI", 10, "bold"),
    fg=GREEN,
    bg=BG
)

status_label.pack(pady=(0, 15))

footer = tk.Label(
    root,
    text="MESS MASTER AI  |  COMPUTER VISION FOOD CLASSIFIER",
    font=("Segoe UI", 9),
    fg=MUTED,
    bg=BG
)

footer.pack(pady=5)

root.mainloop()
