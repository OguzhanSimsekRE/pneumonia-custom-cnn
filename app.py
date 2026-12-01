from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
import gradio as gr

model = tf.keras.models.load_model(Path(__file__).parent / 'pneumonia.keras', compile=False)


def classify(image):
    if image is None:
        raise gr.Error('Upload a JPG, JPEG or PNG image.')
    image = image.convert('L').resize((128, 128), Image.Resampling.BILINEAR)
    x = np.asarray(image, dtype=np.float32)[None, ..., None] / 255.0
    probability = float(model(x, training=False).numpy()[0, 0])
    label = 'Pneumonia' if probability >= 0.5 else 'Normal'
    return label, {'Normal': 1 - probability, 'Pneumonia': probability}


with gr.Blocks() as demo:
    gr.Markdown('# Pneumonia Classification Using a Customized CNN')
    gr.Markdown('Upload a chest X-ray (JPG, JPEG or PNG) to obtain the predicted category and model probability scores.')
    image = gr.Image(type='pil', sources=['upload'], label='Chest X-ray', image_mode='L')
    with gr.Row():
        classify_button = gr.Button('Classify Image', variant='primary')
        clear_button = gr.ClearButton(value='Clear')
    prediction = gr.Textbox(label='Predicted category', interactive=False)
    scores = gr.Label(label='Class-wise probability scores', num_top_classes=2)
    classify_button.click(classify, inputs=image, outputs=[prediction, scores], api_name='classify')
    clear_button.add([image, prediction, scores])
    gr.Markdown('**Academic and research use only.** This model is not clinically validated and is not a medical diagnostic tool. Do not upload identifiable patient images.')

if __name__ == '__main__':
    demo.launch()
