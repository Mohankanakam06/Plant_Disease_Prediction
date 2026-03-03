import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the trained model
# Try loading the .keras model first (newer format), then fallback to .h5
model_path_keras = 'trained_model.keras'
model_path_h5 = 'trained_model.h5'

try:
    print(f"Attempting to load model from {model_path_keras}...")
    model = tf.keras.models.load_model(model_path_keras)
    print("Model loaded successfully from .keras file.")
except Exception as e_keras:
    print(f"Failed to load .keras model: {e_keras}")
    try:
        print(f"Attempting to load model from {model_path_h5}...")
        model = tf.keras.models.load_model(model_path_h5)
        print("Model loaded successfully from .h5 file.")
    except Exception as e_h5:
        print(f"Failed to load .h5 model: {e_h5}")
        print("Error: Could not load any model. Please check if 'trained_model.keras' or 'trained_model.h5' exists.")
        model = None

def model_prediction(test_image):
    if model is None:
        return "Model not loaded. Please check the server logs."
    
    # Preprocess the image
    image = Image.fromarray(test_image)
    image = image.resize((128, 128))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr])  # Convert single image to a batch
    
    # Predict
    prediction = model.predict(input_arr)
    result_index = np.argmax(prediction)
    confidence = np.max(prediction)
    
    # Class names
    class_names = [
        'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
        'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
        'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 
        'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 
        'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
        'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
        'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
        'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
        'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
        'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
        'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 
        'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
        'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
    ]
    
    predicted_class = class_names[result_index]
    # Format the class name for better readability
    readable_name = predicted_class.replace("___", " - ").replace("_", " ")
    
    return f"{readable_name}\n(Confidence: {confidence:.2f})"

# Create Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as iface:
    gr.Markdown(
        """
        # 🌿 Plant Disease Recognition System 🔍
        
        Upload an image of a plant leaf to detect potential diseases. 
        Our AI model analyzes the image to identify signs of common plant diseases.
        """
    )
    
    with gr.Tabs():
        with gr.TabItem("Disease Recognition"):
            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(type="numpy", label="Upload Leaf Image")
                    predict_btn = gr.Button("Analyze", variant="primary")
                
                with gr.Column():
                    output_text = gr.Textbox(label="Prediction Result", lines=4)
            
            predict_btn.click(fn=model_prediction, inputs=image_input, outputs=output_text)
            
            gr.Markdown(
                """
                ### Supported Plants:
                Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato
                """
            )
        
        with gr.TabItem("About"):
            gr.Markdown(
                """
                #### About Dataset
                This dataset is recreated using offline augmentation from the original dataset. The dataset consists of about 87K RGB images of healthy and diseased crop leaves which is categorized into 38 different classes.
                
                #### Content
                1. Train (70295 images)
                2. Valid (17572 images)
                3. Test (33 images)
                
                #### Goal
                The mission is to help in identifying plant diseases efficiently. Upload an image of a plant, and the system will analyze it to detect any signs of diseases.
                """
            )

if __name__ == "__main__":
    iface.launch()
