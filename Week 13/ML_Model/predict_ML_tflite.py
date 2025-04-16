import numpy as np
from sense_hat import SenseHat
import tflite_runtime.interpreter as tflite
import time

# Initialize SenseHat
sense = SenseHat()

# Load the TensorFlow Lite model
interpreter = tflite.Interpreter(model_path="ML_Test_RT_JM.tflite")
interpreter.allocate_tensors()

# Get input and output tensors
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Check model input shape
expected_input_shape = input_details[0]['shape'][1]  # usually 61

# Function to get gyro/accel data from SenseHat
def get_gyro_accel_data():
    accel = sense.get_accelerometer_raw()
    gyro = sense.get_gyroscope_raw()
    data = np.array([accel['x'], accel['y'], accel['z'], gyro['x'], gyro['y'], gyro['z']])
    return data

# Function to make a prediction based on gyro/accel data
def predict(data):
    data = data.reshape((1, -1)).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    prediction = np.argmax(output_data)
    return prediction

# Function to update LED matrix based on prediction
def update_led_matrix(prediction):
    if prediction == 0:
        color = (0, 0, 255)  # Blue for sitting
        print("Sitting")
    elif prediction == 1:
        color = (255, 255, 0)  # Yellow for standing
        print("Standing")
    elif prediction == 2:
        color = (0, 255, 0)  # Green for walking
        print("Walking")
    elif prediction == 3:
        color = (255, 0, 0)  # Red for falling
        print("Falling")
    else:
        color = (255, 255, 255)  # White for unknown
        print("Unknown")

    sense.clear(color)

# Calculate how many sensor frames are needed to match model input size
frame_size = 6  # 3 accel + 3 gyro
window_size = (expected_input_shape + frame_size - 1) // frame_size

data_window = []

# Main loop to continuously get data, make predictions, and update LED matrix
while True:
    data = get_gyro_accel_data()
    data_window.append(data)

    if len(data_window) == window_size:
        data_np = np.array(data_window).flatten()[:expected_input_shape]
        prediction = predict(data_np)
        update_led_matrix(prediction)
        data_window.pop(0)  # maintain rolling window

    time.sleep(0.1)  # Add delay to control sampling rate
