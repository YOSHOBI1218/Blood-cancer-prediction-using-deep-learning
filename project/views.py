import os
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import tensorflow as tf

from django.conf import settings
from django.core.files.storage import FileSystemStorage
from django.shortcuts import render, redirect
from tensorflow.keras.utils import load_img, img_to_array # type: ignore

# ==============================
# 1. Load Keras model once
# ==============================

MODEL_PATH = os.path.join(settings.BASE_DIR, "ml_model", "cell_type_classifier.keras")
print("Loading model from:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully.")

# Get expected input size from model: (None, H, W, C)
input_shape = model.input_shape
if len(input_shape) != 4:
    raise ValueError(f"Unexpected input shape for image model: {input_shape}")

IMG_HEIGHT, IMG_WIDTH = input_shape[1], input_shape[2]

# Must be in the SAME ORDER as train_ds.class_names printed during training
CLASS_NAMES = ["basophil", "erythroblast", "monocyte", "myeloblast", "seg_neutrophil"]

POSITIVE_CLASS_NAME = "myeloblast"  # we treat this as "cancer-suspected"
THRESHOLD = 0.8  # probability threshold for positive vs negative


# ==============================
# 2. Preprocess helper
# ==============================

def preprocess_image(file_path: str):
    """
    Load image from path, resize to model size and convert to array.
    NOTE: we do NOT divide by 255 here, because the model already
    has a Rescaling(1./255) layer inside (same as your working script).
    """
    img = load_img(file_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # (1, H, W, C)
    return img_array


# ==============================
# 3. Result view
# ==============================

def result(request):
    # Only handle POST with an image upload
    if request.method == "POST" and request.FILES.get("image"):
        image_file = request.FILES["image"]

        # Save image so we can display it on the result page
        fs = FileSystemStorage()
        filename = fs.save(image_file.name, image_file)
        image_url = fs.url(filename)
        file_path = fs.path(filename)

        # Debug (optional)
        print("DEBUG: saved file at:", file_path, "URL:", image_url)

        # Preprocess & predict (same as your working script)
        x = preprocess_image(file_path)       # (1, H, W, C)
        preds = model.predict(x)             # (1, num_classes)
        probs = preds[0]                     # (num_classes,)

        print("DEBUG probs:", probs)

        # ---- Multi-class prediction ----
        best_idx = int(np.argmax(probs))
        best_class = CLASS_NAMES[best_idx]
        best_prob = float(probs[best_idx])   # this is our "accuracy"/confidence

        # ---- Probability for myeloblast (positive class) ----
        pos_idx = CLASS_NAMES.index(POSITIVE_CLASS_NAME)
        prob_pos = float(probs[pos_idx])

        # 🔑 POSITIVE if:
        #    predicted class is myeloblast AND
        #    myeloblast prob >= THRESHOLD
        is_positive = (best_class == POSITIVE_CLASS_NAME) and (prob_pos >= THRESHOLD)

        # Text for UI
        status_text = "Positive" if is_positive else "Negative"

        print(
            f"DEBUG best_class={best_class}, "
            f"best_prob={best_prob:.3f}, "
            f"{POSITIVE_CLASS_NAME}_prob={prob_pos:.3f}, "
            f"is_positive={is_positive}"
        )

        # list == 1 => Warning, list == 0 => Normal (if you still use this in template)
        predicted_flag = 1 if is_positive else 0

        context = {
            # For your old logic
            "list": predicted_flag,

            # New, clearer fields:
            "predicted_label": best_class,                 # e.g. "myeloblast" or "basophil"
            "status": status_text,                         # "Positive" or "Negative"
            "accuracy": f"{best_prob * 100:.2f}",          # accuracy/confidence of predicted class

            # Extra info if you want to show it:
            "positive_class": POSITIVE_CLASS_NAME,         # "myeloblast"
            "positive_prob": f"{prob_pos * 100:.2f}",      # probability of myeloblast
            "threshold": f"{THRESHOLD * 100:.0f}",         # e.g. "80"

            "image_url": image_url,
        }
        return render(request, "result.html", context)

    # If accessed with GET or no image uploaded, redirect back to upload page
    return redirect("asd")




# ==============================
# 4. Other pages
# ==============================

def index(request):
    return render(request, "index.html")


def asd(request):
    # This should be your upload form page with <form method="POST" enctype="multipart/form-data">
    return render(request, "asd.html")


def about(request):
    return render(request, "about.html")
