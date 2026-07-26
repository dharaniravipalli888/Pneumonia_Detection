import numpy as np
import tensorflow as tf
import cv2

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="top_conv"):
    """
    Generates a Grad-CAM heatmap for the input image.
    EfficientNetB0 handles its own preprocessing (inputs stay 0-255).
    """
    # Extract the nested EfficientNetB0 base model
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or layer.name == "efficientnetb0":
            base_model = layer
            break
            
    if base_model is None:
        raise ValueError("Could not find base model inside the given model.")
    
    # Create a sub-model that outputs both the final base_model output AND the conv layer
    base_model_grad = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[base_model.get_layer(last_conv_layer_name).output, base_model.output]
    )
    
    with tf.GradientTape() as tape:
        # Get conv outputs and base outputs
        conv_outputs, base_outputs = base_model_grad(img_array)
        tape.watch(conv_outputs)
        
        # Pass the base_outputs through the rest of the main model's layers
        # (GlobalAveragePooling2D -> Dropout -> Dense)
        x = base_outputs
        for layer in model.layers:
            if layer == base_model or isinstance(layer, tf.keras.layers.InputLayer):
                continue
            x = layer(x)
        
        # x is now the final prediction (probability of Pneumonia)
        preds = x
        loss = preds[:, 0] # For binary classification, loss is just the probability score
        
    # Get gradients of the probability with respect to the feature map
    grads = tape.gradient(loss, conv_outputs)
    
    # Pool gradients over the height and width
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weigh the feature maps by the pooled gradients
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalize between 0 and 1
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def overlay_heatmap(img_array_or_path, heatmap, alpha=0.4):
    """
    Overlays the generated heatmap onto the original image.
    Returns the superimposed image as a base64 encoded string.
    """
    import base64
    
    if isinstance(img_array_or_path, str):
        img = cv2.imread(img_array_or_path)
    else:
        # Assume it's a numpy array (cv2 image)
        img = img_array_or_path
        
    # Resize heatmap to match image size
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Convert heatmap to RGB and apply colormap
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Superimpose the heatmap on original image
    superimposed_img = heatmap * alpha + img
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    # Convert to base64
    _, buffer = cv2.imencode('.jpg', superimposed_img)
    heatmap_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return heatmap_base64
